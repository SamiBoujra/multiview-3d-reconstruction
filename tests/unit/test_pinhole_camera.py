"""Phase 1 camera model: validated against stored ground truth, analytics and OpenCV."""

import subprocess
import sys

import numpy as np
import pytest

from mv3d.camera.distortion import BrownConrady
from mv3d.camera.pinhole import (
    Intrinsics, PinholeCamera, center_to_corner_convention, corner_to_center_convention,
)
from mv3d.datasets.io import load_dataset, save_dataset
from mv3d.datasets.synthetic import generate_synthetic_dataset
from tests.conftest import PIXEL_ATOL, REPO_ROOT


@pytest.fixture(scope="module")
def stored_ds(base_cfg, tmp_path_factory):
    """Dataset written to disk and reloaded: the camera model only sees stored data."""
    d = tmp_path_factory.mktemp("ds") / "ds"
    save_dataset(generate_synthetic_dataset(base_cfg), d, config=base_cfg)
    return load_dataset(d)


def test_camera_module_does_not_import_the_generator():
    code = ("import sys, mv3d.camera.pinhole, mv3d.camera.distortion, mv3d.geometry.triangulation,"
            "mv3d.geometry.epipolar, mv3d.geometry.pnp;"
            "assert 'mv3d.datasets.synthetic' not in sys.modules, 'generator imported'")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_projection_matches_stored_ground_truth(stored_ds):
    o = stored_ds.observations
    for c in stored_ds.cameras:
        cam = PinholeCamera.from_dataset_camera(c)
        m = o.camera_ids == c.camera_id
        p = cam.project(stored_ds.points3d[o.point_ids[m]])
        assert p.in_front.all()
        np.testing.assert_allclose(p.uv, o.uv_gt[m], rtol=0, atol=PIXEL_ATOL)
        np.testing.assert_allclose(p.depth, o.depth[m], rtol=0, atol=1e-12)


def test_visibility_rule_matches_stored_masks(stored_ds):
    for i, c in enumerate(stored_ds.cameras):
        cam = PinholeCamera.from_dataset_camera(c)
        p = cam.project(stored_ds.points3d)
        np.testing.assert_array_equal(p.in_front & cam.intrinsics.in_image(p.uv),
                                      stored_ds.geometric_visibility[i])


def test_analytical_example():
    R = np.array([[0.0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    cam = PinholeCamera(Intrinsics(800, 800, 320, 240, 640, 480), R, np.array([0.0, 0, 4]))
    p = cam.project(np.array([[0.0, 0.5, -0.25]]))
    np.testing.assert_allclose(p.uv, [[420.0, 290.0]], atol=PIXEL_ATOL)
    np.testing.assert_allclose(cam.center, [4, 0, 0], atol=1e-15)
    behind = cam.project(np.array([[5.0, 0, 0]]))
    assert not behind.in_front[0] and np.isnan(behind.uv).all()


@pytest.mark.parametrize("dist", [None, BrownConrady(-0.25, 0.08, 1e-3, -2e-3, -0.01)])
def test_backprojection_inverts_projection(stored_ds, dist):
    cam = PinholeCamera.from_dataset_camera(stored_ds.cameras[2], dist)
    X = stored_ds.points3d
    p = cam.project(X)
    np.testing.assert_allclose(cam.backproject(p.uv, p.depth), X, atol=1e-10)
    origin, d = cam.rays_world(p.uv)
    v = X - origin
    np.testing.assert_allclose(np.linalg.norm(np.cross(v, d), axis=1), 0, atol=1e-10)  # X on its ray
    assert np.all(np.einsum("ij,ij->i", v, d) > 0)


def test_projection_matrix_matches_projection(stored_ds):
    cam = PinholeCamera.from_dataset_camera(stored_ds.cameras[5])
    Xh = np.hstack([stored_ds.points3d, np.ones((stored_ds.num_points, 1))])
    x = Xh @ cam.projection_matrix.T
    np.testing.assert_allclose(x[:, :2] / x[:, 2:], cam.project(stored_ds.points3d).uv, atol=PIXEL_ATOL)


def test_intrinsics_helpers():
    K = np.array([[800.0, 0, 320], [0, 790, 240], [0, 0, 1]])
    k = Intrinsics.from_K(K, 640, 480)
    np.testing.assert_allclose(k.K @ k.K_inv, np.eye(3), atol=1e-15)
    uv = np.array([[10.0, 20.0], [639.0, 479.0]])
    np.testing.assert_allclose(k.normalized_to_pixel(k.pixel_to_normalized(uv)), uv, atol=1e-12)
    assert k.in_image(np.array([[0, 0], [639, 479], [-1e-9, 0], [0, 479.0001], [np.nan, 1]])).tolist() == \
        [True, True, False, False, False]
    with pytest.raises(ValueError):
        Intrinsics.from_K(np.array([[800.0, 1, 320], [0, 800, 240], [0, 0, 1]]), 640, 480)


def test_pixel_convention_conversion():
    # ETH3D: origin at the image corner, so the first pixel centre is (0.5, 0.5).
    np.testing.assert_array_equal(corner_to_center_convention([[0.5, 0.5]]), [[0.0, 0.0]])
    np.testing.assert_array_equal(center_to_corner_convention([[0.0, 0.0]]), [[0.5, 0.5]])
