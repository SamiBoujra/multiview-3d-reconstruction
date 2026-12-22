"""Phase 6 synthetic stereo dataset, degradations and rectified-to-view depth (no PyTorch)."""

import json
import sys

import numpy as np
import pytest

from mv3d.datasets import degradations
from mv3d.datasets.rendered import ground_truth_depth
from mv3d.datasets.stereo_synthetic import (build_faces, load_sample, render_pair, sample_rig, sample_scene,
                                            save_sample, texture_hash)
from mv3d.stereo.rectify import rectify_pair
from mv3d.stereo.reproject import rectified_depth_to_view
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def pair():
    spec = sample_scene(123, "base")
    return spec, render_pair(spec, 0, 160, 120)


def test_scene_is_deterministic_and_families_differ():
    a, b = sample_scene(5, "base"), sample_scene(5, "base")
    assert json.dumps(a) == json.dumps(b)
    g = sample_scene(5, "geometry")
    assert any(abs(x["ypr_rad"][1]) > 0 for x in g["boxes"])
    assert all(x["ypr_rad"][1] == 0 for x in a["boxes"])
    assert sample_scene(5, "texture")["texture_model"] == "grating"
    with pytest.raises(ValueError):
        sample_scene(5, "nope")


def test_disparity_equation_and_masks(pair):
    spec, s = pair
    assert s.left.shape == s.right.shape == s.disparity.shape == (120, 160)
    assert s.left.dtype == np.uint8
    f, B = s.meta["focal_px"], s.meta["baseline_m"]
    surf = np.isfinite(s.depth)
    np.testing.assert_allclose(s.disparity[surf], f * B / s.depth[surf], rtol=1e-6)
    assert np.all(s.disparity[surf] > 0)  # positive convention d = u_L - u_R
    assert not np.any(s.valid & ~surf)  # supervision only on surfaces
    np.testing.assert_array_equal(s.occluded, surf & ~s.valid)
    # checked against the exact projection into the right camera (float32 storage only)
    assert s.meta["max_disparity_formula_error_px"] < 1e-4
    assert s.meta["max_row_error_px"] < 1e-9


def test_right_camera_is_shifted_along_x():
    spec = sample_scene(7, "base")
    L, R, meta = sample_rig(7, 1, spec)
    np.testing.assert_allclose(R.center - L.center, meta["baseline_m"] * L.R_cw[0], atol=1e-12)
    np.testing.assert_allclose(R.R_cw, L.R_cw)
    _, _, m2 = sample_rig(7, 1, spec, baseline_m=0.4)
    assert m2["baseline_m"] == 0.4 and m2["focal_px"] == meta["focal_px"]  # same viewpoint, new baseline


def test_save_load_roundtrip(tmp_path, pair):
    _, s = pair
    save_sample(tmp_path / "x.npz", s)
    t = load_sample(tmp_path / "x.npz")
    np.testing.assert_array_equal(t.left, s.left)
    np.testing.assert_array_equal(t.valid, s.valid)
    assert t.meta == json.loads(json.dumps(s.meta))


def test_textures_differ_between_scenes():
    assert texture_hash(build_faces(sample_scene(1, "base"))[0]) != texture_hash(build_faces(sample_scene(2, "base"))[0])


def test_prepare_script_and_split_separation(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import prepare_neural_dataset as P

    base = (REPO_ROOT / "configs" / "phase6.yaml").as_posix()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"""_base_: {base}
phase6:
  dataset:
    width: 96
    height: 72
    rigs_per_scene: 2
    splits:
      train: {{family: base, seed_base: 10, scenes: 2}}
      val:   {{family: base, seed_base: 20, scenes: 1}}
      test: {{family: base, seed_base: 30, scenes: 0}}
      test_geometry: {{family: geometry, seed_base: 40, scenes: 0}}
      test_texture: {{family: texture, seed_base: 50, scenes: 0}}
""")
    assert P.main(["--config", str(cfg), "--out", str(tmp_path / "d"), "--workers", "1"]) == 0
    man = json.loads((tmp_path / "d" / "manifest.json").read_text())
    assert man["num_pairs"] == 6
    tr = {e["scene_seed"] for e in man["pairs"] if e["split"] == "train"}
    va = {e["scene_seed"] for e in man["pairs"] if e["split"] == "val"}
    assert tr == {10, 11} and va == {20} and not tr & va
    # overlapping seed ranges are refused
    cfg.write_text(cfg.read_text().replace("seed_base: 20", "seed_base: 11"))
    with pytest.raises(RuntimeError, match="share"):
        P.main(["--config", str(cfg), "--out", str(tmp_path / "e"), "--workers", "1"])


@pytest.mark.parametrize("kind,level", [("noise", 5), ("motion_blur", 5), ("defocus", 2), ("exposure", 0.5),
                                        ("jpeg", 30), ("vertical_shift", 1), ("yaw_error", 0.2)])
def test_degradations_shapes(kind, level):
    rng = np.random.default_rng(0)
    L = rng.integers(0, 256, (40, 60), dtype=np.uint8)
    R = rng.integers(0, 256, (40, 60), dtype=np.uint8)
    a, b = degradations.apply(L, R, kind, level, np.random.default_rng(1), focal_px=50.0)
    assert a.shape == L.shape and b.shape == R.shape and a.dtype == b.dtype == np.uint8
    assert not np.array_equal(b, R)


def test_degradation_identities_and_shift():
    rng = np.random.default_rng(0)
    L = rng.integers(0, 256, (40, 60), dtype=np.uint8)
    R = rng.integers(0, 256, (40, 60), dtype=np.uint8)
    for kind, level in [("noise", 0), ("motion_blur", 0), ("defocus", 0), ("exposure", 1.0), ("jpeg", 100),
                        ("vertical_shift", 0), ("yaw_error", 0)]:
        a, b = degradations.apply(L, R, kind, level, rng, focal_px=50.0)
        np.testing.assert_array_equal(a, L)
        np.testing.assert_array_equal(b, R)
    _, b = degradations.apply(L, R, "vertical_shift", 2, rng)
    np.testing.assert_array_equal(b[2:], R[:-2])  # content moved down by 2 rows
    with pytest.raises(ValueError):
        degradations.apply(L, R, "nope", 1, rng)


def test_rectified_depth_back_to_view_is_exact():
    spec = sample_scene(3, "base")
    faces, _ = build_faces(spec)
    L, _, _ = sample_rig(3, 0, spec, 160, 120)
    c = L.center
    # a converging second camera: rotate about the vertical through the target
    ang = np.radians(15)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    c2 = Rz @ c
    R2 = L.R_cw @ Rz.T
    cam2 = L.with_pose(R2, -R2 @ c2)
    pr = rectify_pair(L, cam2)
    if pr.swapped:
        pr = rectify_pair(cam2, L)
        L, cam2 = cam2, L
    zr, _ = ground_truth_depth(faces, pr.left)
    zo = rectified_depth_to_view(pr, np.where(np.isfinite(zr), zr, np.nan), L)
    g, _ = ground_truth_depth(faces, L)
    m = np.isfinite(g) & np.isfinite(zo)
    assert m.sum() > 0.5 * np.isfinite(g).sum()
    assert np.median(np.abs(zo - g)[m]) < 1e-6
    with pytest.raises(ValueError):
        rectified_depth_to_view(pr, zr, cam2)


def test_reconstruction_right_image_shift_makes_disparities_non_negative():
    sys.path.insert(0, str(REPO_ROOT / "experiments"))
    from phase6_reconstruction import shift_right

    rng = np.random.default_rng(0)
    L = rng.integers(0, 256, (20, 80)).astype(np.float32)
    d = -7  # negative disparity: u_R = u_L + 7
    R = np.zeros_like(L)
    R[:, 7:] = L[:, :-7]
    s = -10  # lower end of the disparity range
    Rs = shift_right(R, s)
    dp = d - s  # expected d' = 3 >= 0:  L(x) == Rs(x - d')
    np.testing.assert_array_equal(L[:, 20:60], Rs[:, 20 - dp:60 - dp])
