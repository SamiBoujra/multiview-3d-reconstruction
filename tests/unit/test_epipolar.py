import cv2
import numpy as np
import pytest

from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.rng import stream_rng
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.datasets.tracks import dense_tracks
from mv3d.evaluation.metrics import rotation_error_deg, translation_direction_error_deg
from mv3d.geometry.epipolar import (
    decompose_essential, essential_8point, essential_from_pose, estimate_relative_pose,
    fundamental_8point, fundamental_from_essential, recover_pose, sampson_distance,
)
from mv3d.geometry.transforms import relative_pose


def _pair(cfg, i=0, j=1):
    ds = generate_synthetic_dataset(cfg)
    cams = [PinholeCamera.from_dataset_camera(c) for c in ds.cameras]
    tr = dense_tracks(ds)
    m = tr.mask[:, i] & tr.mask[:, j]
    x1, _ = cams[i].normalized(tr.uv[m, i])
    x2, _ = cams[j].normalized(tr.uv[m, j])
    Rg, tg = relative_pose(cams[i].R_cw, cams[i].t_cw, cams[j].R_cw, cams[j].t_cw)
    out = tr.is_outlier[m, i] | tr.is_outlier[m, j]
    return cams, tr.uv[m, i], tr.uv[m, j], x1, x2, Rg, tg, out


def test_ground_truth_essential_satisfies_constraint(base_cfg):
    cams, u1, u2, x1, x2, Rg, tg, _ = _pair(base_cfg)
    E = essential_from_pose(Rg, tg)
    h = lambda x: np.column_stack([x, np.ones(len(x))])  # noqa: E731
    assert np.abs(np.einsum("ni,ij,nj->n", h(x2), E, h(x1))).max() < 1e-12
    F = fundamental_from_essential(E, cams[0].intrinsics.K, cams[1].intrinsics.K)
    assert sampson_distance(F, u1, u2).max() < 1e-9  # pixels


def test_sampson_analytical_example():
    # Pure x-translation: epipolar lines are horizontal; a vertical disparity d gives d / sqrt(2).
    E = essential_from_pose(np.eye(3), np.array([1.0, 0, 0]))
    d = sampson_distance(E, np.array([[0.0, 0.0]]), np.array([[0.0, 0.3]]))
    assert d[0] == pytest.approx(0.3 / np.sqrt(2), abs=1e-15)


@pytest.mark.parametrize("pair", [(0, 1), (0, 2), (3, 5)])
def test_eight_point_exact_on_noise_free_data(base_cfg, pair):
    _, _, _, x1, x2, Rg, tg, _ = _pair(base_cfg, *pair)
    E = essential_8point(x1, x2)
    assert any(rotation_error_deg(R, Rg) < 1e-8 and translation_direction_error_deg(t, tg) < 1e-8
               for R, t in decompose_essential(E))
    R, t, front = recover_pose(E, x1, x2)
    assert front.all()
    assert rotation_error_deg(R, Rg) < 1e-8
    assert translation_direction_error_deg(t, tg) < 1e-8


def test_fundamental_matches_opencv(make_cfg):
    _, u1, u2, *_ = _pair(make_cfg("dataset.noise.sigma_px=0.5"))
    F = fundamental_8point(u1, u2)
    Fc, _ = cv2.findFundamentalMat(u1, u2, cv2.FM_8POINT)
    Fc = Fc / np.linalg.norm(Fc)
    s = np.sign(np.sum(F * Fc))
    np.testing.assert_allclose(F, s * Fc, atol=1e-6)


def test_refinement_improves_noisy_linear_estimate(make_cfg):
    errs = {True: [], False: []}
    for seed in range(5):
        _, _, _, x1, x2, Rg, tg, _ = _pair(make_cfg("dataset.noise.sigma_px=0.5", f"seed={seed}"))
        for refine in (False, True):
            r = estimate_relative_pose(x1, x2, robust=False, refine=refine)
            errs[refine].append(translation_direction_error_deg(r["t"], tg))
    assert np.median(errs[True]) < np.median(errs[False])


def test_robust_estimation_with_outliers(make_cfg):
    _, _, _, x1, x2, Rg, tg, out = _pair(make_cfg("dataset.noise.sigma_px=0.5", "dataset.outliers.fraction=0.25"))
    r = estimate_relative_pose(x1, x2, threshold=2.0 / 800, rng=stream_rng(0, "ransac"))
    assert rotation_error_deg(r["R"], Rg) < 0.5
    assert translation_direction_error_deg(r["t"], tg) < 0.5
    inl = r["inliers"]
    assert (inl & ~out).sum() / inl.sum() > 0.95  # precision
    assert (inl & ~out).sum() / (~out).sum() > 0.9  # recall
    r2 = estimate_relative_pose(x1, x2, threshold=2.0 / 800, rng=stream_rng(0, "ransac"))
    np.testing.assert_array_equal(r["R"], r2["R"])  # deterministic given the seed


def test_minimal_eight_point_sample_is_exact(base_cfg):
    """Regression: an 8x9 system needs the full SVD (thin SVD drops the null vector)."""
    _, _, _, x1, x2, Rg, tg, _ = _pair(base_cfg)
    E = essential_8point(x1[:8], x2[:8])
    R, t, _ = recover_pose(E, x1, x2)
    assert rotation_error_deg(R, Rg) < 1e-6
