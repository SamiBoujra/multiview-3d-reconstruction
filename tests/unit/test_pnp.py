import cv2
import numpy as np
import pytest

from mv3d.camera.distortion import BrownConrady
from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.rng import stream_rng
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.datasets.tracks import dense_tracks
from mv3d.evaluation.metrics import camera_center_error_m, rotation_error_deg
from mv3d.geometry.pnp import pnp_dlt, refine_pose, solve_pnp, solve_pnp_ransac
from mv3d.geometry.transforms import pose_retract


def _view(cfg, v=3):
    ds = generate_synthetic_dataset(cfg)
    cam = PinholeCamera.from_dataset_camera(ds.cameras[v])
    tr = dense_tracks(ds)
    m = tr.mask[:, v]
    return cam, ds.points3d[m], tr.uv[m, v], tr.is_outlier[m, v]


@pytest.mark.parametrize("v", range(8))
def test_dlt_exact_on_noise_free_data(base_cfg, v):
    cam, X, uv, _ = _view(base_cfg, v)
    R, t = pnp_dlt(X, cam.normalized(uv)[0])
    assert rotation_error_deg(R, cam.R_cw) < 1e-9
    assert camera_center_error_m(R, t, cam.R_cw, cam.t_cw) < 1e-10


def test_refinement_converges_from_perturbed_pose(base_cfg):
    cam, X, uv, _ = _view(base_cfg)
    R0, t0 = pose_retract(cam.R_cw, cam.t_cw, np.array([0.05, -0.03, 0.02, 0.1, -0.1, 0.2]))
    R, t, rms = refine_pose(cam, R0, t0, X, uv)
    assert rms < 1e-9
    assert rotation_error_deg(R, cam.R_cw) < 1e-9


def test_matches_opencv_iterative_on_noisy_data(make_cfg):
    """Both minimise the same pixel reprojection error, so they must reach the same optimum."""
    cam, X, uv, _ = _view(make_cfg("dataset.noise.sigma_px=1.0"))
    R, t = solve_pnp(cam, X, uv)
    ok, rvec, tvec = cv2.solvePnP(X, uv, cam.intrinsics.K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    assert ok
    Rc = cv2.Rodrigues(rvec)[0]
    assert rotation_error_deg(R, Rc) < 1e-5
    assert camera_center_error_m(R, t, Rc, tvec.ravel()) < 1e-6


def test_pnp_with_distortion(base_cfg):
    ds = generate_synthetic_dataset(base_cfg)
    d = BrownConrady(-0.2, 0.05, 1e-3, -1e-3, 0.0)
    cam = PinholeCamera.from_dataset_camera(ds.cameras[1], d)
    uv = cam.project(ds.points3d).uv  # distorted, noise-free
    R, t = solve_pnp(cam, ds.points3d, uv)
    assert rotation_error_deg(R, cam.R_cw) < 1e-8


def test_ransac_rejects_outliers(make_cfg):
    cam, X, uv, out = _view(make_cfg("dataset.noise.sigma_px=0.5", "dataset.outliers.fraction=0.3"))
    res = solve_pnp_ransac(cam, X, uv, 3.0, stream_rng(0, "pnp"))
    R, t = res.model
    assert rotation_error_deg(R, cam.R_cw) < 0.1
    assert camera_center_error_m(R, t, cam.R_cw, cam.t_cw) < 0.01
    assert (res.inliers & out).sum() / res.inliers.sum() < 0.03


def test_too_few_points_returns_none():
    assert pnp_dlt(np.zeros((5, 3)), np.zeros((5, 2))) is None


def test_minimal_six_point_dlt_is_exact(base_cfg):
    cam, X, uv, _ = _view(base_cfg)
    R, t = pnp_dlt(X[:6], cam.normalized(uv[:6])[0])
    assert rotation_error_deg(R, cam.R_cw) < 1e-6
