import cv2
import numpy as np
import pytest

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.datasets.tracks import dense_tracks
from mv3d.geometry.triangulation import refine_points, triangulate, triangulation_angle_deg

METHODS = ["dlt", "midpoint", "dlt+lm", "midpoint+lm"]


def _setup(cfg):
    ds = generate_synthetic_dataset(cfg)
    return ds, [PinholeCamera.from_dataset_camera(c) for c in ds.cameras], dense_tracks(ds)


@pytest.mark.parametrize("method", METHODS)
def test_exact_on_noise_free_data(base_cfg, method):
    ds, cams, tr = _setup(base_cfg)
    X = triangulate(cams, tr.uv, tr.mask, method)
    np.testing.assert_allclose(X, ds.points3d, atol=1e-10)


def test_matches_opencv_two_view(make_cfg):
    ds, cams, tr = _setup(make_cfg("dataset.noise.sigma_px=0.5"))
    m = tr.mask[:, 0] & tr.mask[:, 1]
    mask = np.zeros_like(tr.mask)
    mask[m, 0] = mask[m, 1] = True
    X = triangulate(cams, tr.uv, mask, "dlt")[m]
    Xh = cv2.triangulatePoints(cams[0].projection_matrix, cams[1].projection_matrix,
                               tr.uv[m, 0].T, tr.uv[m, 1].T)
    # Both are linear DLT solutions; OpenCV works in pixels, we in normalised coordinates,
    # so they minimise different algebraic errors: agree to well below the noise-induced error.
    np.testing.assert_allclose(X, (Xh[:3] / Xh[3]).T, atol=1e-4)


def test_fewer_than_two_views_gives_nan(base_cfg):
    ds, cams, tr = _setup(base_cfg)
    mask = tr.mask.copy()
    mask[0] = False
    mask[1, 1:] = False
    for method in METHODS:
        X = triangulate(cams, tr.uv, mask, method)
        assert np.isnan(X[0]).all() and np.isnan(X[1]).all() and np.isfinite(X[2:]).all()


def test_lm_never_increases_reprojection_error(make_cfg):
    ds, cams, tr = _setup(make_cfg("dataset.noise.sigma_px=1.0"))
    X0 = triangulate(cams, tr.uv, tr.mask, "dlt")
    _, rms0 = refine_points(cams, tr.uv, tr.mask, X0, max_iter=0)
    X1, rms1 = refine_points(cams, tr.uv, tr.mask, X0)
    assert np.all(rms1 <= rms0 + 1e-12)
    assert np.mean(rms1) < np.mean(rms0)


def test_triangulation_angle_analytical():
    K = Intrinsics(500, 500, 320, 240, 640, 480)
    cams = [PinholeCamera(K, np.eye(3), np.array([-1.0, 0, 0])),  # centre (1, 0, 0)
            PinholeCamera(K, np.eye(3), np.array([1.0, 0, 0]))]  # centre (-1, 0, 0)
    centers = np.stack([c.center for c in cams])
    ang = triangulation_angle_deg(centers, np.array([[0.0, 0, 1]]), np.ones((1, 2), bool))
    assert ang[0] == pytest.approx(90.0, abs=1e-12)
