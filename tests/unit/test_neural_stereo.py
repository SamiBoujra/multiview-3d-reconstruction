"""Phase 6 neural stereo: preprocessing, augmentations, loss, small network, training, RAFT adapter.

Skipped without PyTorch. RAFT-Stereo tests also need ``third_party/`` (fetched by
``scripts/fetch_neural_assets.py``) and are skipped otherwise; they run on the CPU at low
resolution. Expensive GPU experiments are not part of the test suite.
"""

import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mv3d.neural.stereo.inference import StereoPredictor  # noqa: E402
from mv3d.neural.stereo.preprocessing import Padder, depth_to_disparity, disparity_to_depth, to_tensor  # noqa: E402
from mv3d.neural.stereo.tiny import TinyStereo  # noqa: E402
from mv3d.neural.training import checkpoint as ckpt  # noqa: E402
from mv3d.neural.training.augmentations import AugmentConfig, augment, crop, scale, vflip  # noqa: E402
from mv3d.neural.training.losses import sequence_loss  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402


def textured(h, w, seed=0):
    import cv2

    rng = np.random.default_rng(seed)
    x = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 1.5)
    return np.clip(128 + 60 * x / x.std(), 0, 255).astype(np.uint8)


def shifted_pair(h=64, w=96, d=5):
    """Right image with constant disparity d: R(x) = L(x + d)."""
    L = textured(h, w)
    R = np.zeros_like(L)
    R[:, :-d] = L[:, d:]
    disp = np.full((h, w), float(d), np.float32)
    valid = np.zeros((h, w), bool)
    valid[:, d:] = True
    return L, R, disp, valid


# --------------------------------------------------------------------------- preprocessing
def test_to_tensor_and_padding_roundtrip():
    img = textured(37, 53)
    t = to_tensor(img)
    assert t.shape == (1, 3, 37, 53) and t.dtype == torch.float32
    assert torch.equal(t[0, 0], t[0, 2]) and float(t.max()) <= 255
    pad = Padder(t.shape, 32)
    (p,) = pad(t)
    assert p.shape[-2] % 32 == 0 and p.shape[-1] % 32 == 0
    assert torch.equal(pad.unpad(p), t)
    with pytest.raises(ValueError):
        to_tensor(np.zeros((4, 4, 2)))


def test_disparity_depth_conversion():
    z = np.array([1.0, 2.0, 4.0])
    d = depth_to_disparity(z, 800.0, 0.1, doffs_px=3.0)
    np.testing.assert_allclose(d, [83.0, 43.0, 23.0])
    np.testing.assert_allclose(disparity_to_depth(d, 800.0, 0.1, 3.0), z)
    assert np.isnan(disparity_to_depth(np.array([3.0, 1.0, np.nan]), 800.0, 0.1, 3.0)).all()


# --------------------------------------------------------------------------- augmentations
def warp_check(L, R, D, V):
    """Fraction of valid pixels where L(x) == R(x - D(x)) to within tolerance."""
    h, w = L.shape
    yy, xx = np.nonzero(V)
    xr = np.rint(xx - D[yy, xx]).astype(int)
    ok = (xr >= 0) & (xr < w)
    return np.mean(np.abs(L[yy[ok], xx[ok]].astype(float) - R[yy[ok], xr[ok]].astype(float)) < 1e-3)


def test_geometric_augmentations_keep_correspondence():
    L, R, D, V = shifted_pair(80, 120, 6)
    assert warp_check(L, R, D, V) == 1.0
    assert warp_check(*crop(L, R, D, V, 10, 20, 40, 60)) == 1.0
    assert warp_check(*vflip(L, R, D, V)) == 1.0
    L2, R2, D2, V2 = scale(L.astype(np.float32), R.astype(np.float32), D, V, 2.0)
    assert L2.shape == (160, 240) and np.allclose(D2[V2], 12.0)  # disparity scales with the image


def test_augment_output_and_determinism():
    L, R, D, V = shifted_pair(120, 160, 4)
    cfg = AugmentConfig(crop=(64, 96))
    a = augment(L, R, D, V, np.random.default_rng(3), cfg)
    b = augment(L, R, D, V, np.random.default_rng(3), cfg)
    assert a[0].shape == (64, 96) and a[2].shape == (64, 96)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert a[0].min() >= 0 and a[0].max() <= 255
    ratio = a[2][a[3]] / 4.0  # constant disparity times the drawn scale
    assert np.allclose(ratio, ratio[0]) and 2 ** -0.2 - 1e-6 <= ratio[0] <= 2 ** 0.4 + 1e-6


# --------------------------------------------------------------------------- loss
def test_sequence_loss_matches_reference_formula():
    g = torch.full((1, 1, 4, 4), 3.0)
    v = torch.ones_like(g)
    v[..., 0, 0] = 0  # masked pixel with a large error must not count
    preds = [g + 1.0, g + 0.5, g - 0.25]
    preds[0][..., 0, 0] = 100.0
    loss, met = sequence_loss(preds, g, v, gamma=0.9)
    w = 0.9 ** (15 / 2)
    expected = w ** 2 * 1.0 + w * 0.5 + 0.25
    assert loss.item() == pytest.approx(expected, rel=1e-6)
    assert met["epe"] == pytest.approx(0.25)
    l1, _ = sequence_loss([g + 2.0], g, v)  # T = 1: plain masked L1
    assert l1.item() == pytest.approx(2.0)
    big = torch.full_like(g, 800.0)  # beyond max_disp: excluded
    with pytest.raises(ValueError):
        sequence_loss([big], big, v)


# --------------------------------------------------------------------------- small network
def test_tiny_forward_backward_and_shapes():
    torch.manual_seed(0)
    net = TinyStereo(max_disp=32)
    L, R, D, V = shifted_pair(64, 96, 5)
    l, r = to_tensor(L), to_tensor(R)
    out = net(l, r)
    assert isinstance(out, list) and out[0].shape == (1, 1, 64, 96)
    assert torch.isfinite(out[0]).all() and (out[0] >= 0).all() and (out[0] <= 32).all()
    loss, _ = sequence_loss(out, torch.from_numpy(D)[None, None], torch.from_numpy(V.astype(np.float32))[None, None])
    loss.backward()
    grads = [p.grad for p in net.parameters()]
    assert all(g is not None for g in grads) and any(float(g.abs().sum()) > 0 for g in grads)
    q, d = net(l, r, test_mode=True)
    assert q.shape == (1, 1, 16, 24) and d.shape == (1, 1, 64, 96)
    with pytest.raises(ValueError):
        TinyStereo(max_disp=30)


def test_tiny_learns_a_constant_shift_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    net = TinyStereo(max_disp=32)
    L, R, D, V = shifted_pair(64, 96, 8)
    l, r = to_tensor(L), to_tensor(R)
    g, v = torch.from_numpy(D)[None, None], torch.from_numpy(V.astype(np.float32))[None, None]
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss, met = sequence_loss(net(l, r), g, v)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else met["epe"]
    assert met["epe"] < 0.5 * first  # parameters are updated and the loss decreases
    ckpt.save(tmp_path / "c.pth", net, opt, step=40, meta={"a": 1})
    net2 = TinyStereo(max_disp=32)
    st = ckpt.load(tmp_path / "c.pth", net2)
    assert st["step"] == 40 and st["meta"] == {"a": 1}
    net.eval()
    net2.eval()
    with torch.no_grad():
        assert torch.equal(net(l, r, test_mode=True)[1], net2(l, r, test_mode=True)[1])
    d = StereoPredictor(net2, sign=1.0, device="cpu").predict(L, R)
    assert d.shape == L.shape and d.dtype == np.float32


# --------------------------------------------------------------------------- training loop
def test_trainer_runs_validates_checkpoints_and_resumes(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import prepare_neural_dataset as P

    from mv3d.neural.training.dataset import StereoDataset
    from mv3d.neural.training.trainer import TrainConfig, train

    base = (REPO_ROOT / "configs" / "phase6.yaml").as_posix()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"""_base_: {base}
phase6:
  dataset:
    width: 128
    height: 96
    rigs_per_scene: 2
    splits:
      train: {{family: base, seed_base: 10, scenes: 2}}
      val:   {{family: base, seed_base: 20, scenes: 1}}
      test: {{family: base, seed_base: 30, scenes: 0}}
      test_geometry: {{family: geometry, seed_base: 40, scenes: 0}}
      test_texture: {{family: texture, seed_base: 50, scenes: 0}}
""")
    P.main(["--config", str(cfg), "--out", str(tmp_path / "d"), "--workers", "1"])
    tr = StereoDataset(tmp_path / "d", "train", AugmentConfig(crop=(64, 96)), seed=1)
    va = StereoDataset(tmp_path / "d", "val", None)
    it = tr[0]
    assert it["left"].shape == (3, 64, 96) and it["disp"].shape == (1, 64, 96) and it["valid"].shape == (1, 64, 96)
    tc = TrainConfig(name="t", num_steps=3, batch_size=2, lr=1e-3, train_iters=1, valid_iters=1, val_every=2,
                     mixed_precision=False, freeze_bn=False, num_workers=0, freeze=["encoder"])
    net = TinyStereo(max_disp=64)
    s = train(net, tr, va, tc, tmp_path / "run", sign=1.0, device="cpu")
    assert s["steps"] == 3 and (tmp_path / "run" / "best.pth").exists() and (tmp_path / "run" / "last.pth").exists()
    assert s["params_frozen"] == sum(p.numel() for p in net.encoder.parameters())
    assert s["params_trainable"] + s["params_frozen"] == s["params_total"]
    tc.num_steps = 4
    s2 = train(TinyStereo(max_disp=64), tr, va, tc, tmp_path / "run", sign=1.0, device="cpu", resume=True)
    assert s2["steps"] == 4  # resumed from step 3, one more step


# --------------------------------------------------------------------------- RAFT-Stereo adapter
def _raft_available():
    from mv3d.neural.stereo import raft_stereo as rs

    return rs.raft_dir().exists() and rs.checkpoint_path("sceneflow").exists()


@pytest.mark.skipif(not _raft_available(), reason="third_party RAFT-Stereo code/weights not fetched")
def test_raft_stereo_disparity_sign_on_a_known_shift():
    from mv3d.neural.stereo import raft_stereo as rs

    model = rs.load("sceneflow", device="cpu")
    assert rs.count_parameters(model)["total"] == 11_116_176
    L, R, _, _ = shifted_pair(96, 128, 6)
    d = StereoPredictor(model, iters=12, sign=-1.0, device="cpu").predict(L, R)
    assert d.shape == L.shape
    assert abs(float(np.median(d[:, 16:-16])) - 6.0) < 0.3  # positive disparity convention


@pytest.mark.skipif(not (_raft_available() and torch.cuda.is_available()), reason="needs CUDA and RAFT-Stereo")
def test_raft_stereo_gpu_mixed_precision():
    from mv3d.neural.stereo import raft_stereo as rs

    L, R, _, _ = shifted_pair(96, 128, 6)
    p = StereoPredictor(rs.load("sceneflow"), iters=12, device="cuda", mixed_precision=True)
    d = p.predict(L, R)
    assert np.isfinite(d).all() and abs(float(np.median(d[:, 16:-16])) - 6.0) < 0.3
