"""Camera-pose geometry: analytical example, rotation validity, orientation."""

import numpy as np
import pytest

from mv3d.datasets.schema import Camera
from mv3d.datasets.synthetic import _reference_project, build_cameras, circular_orbit_centers, look_at_rotation
from tests.conftest import PIXEL_ATOL

K_DEFAULT = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1]])


def test_look_at_analytical_example():
    """Camera at (4,0,0) looking at the origin with +Z up.

    By hand: forward z_c = (-1,0,0); right x_c = z_c x up = (0,1,0);
    down y_c = z_c x x_c = (0,0,-1). R_cw rows = (x_c, y_c, z_c).
    t_cw = -R_cw C = (0, 0, 4).
    """
    R = look_at_rotation(np.array([4.0, 0, 0]), np.zeros(3), np.array([0, 0, 1.0]))
    R_expected = np.array([[0.0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    np.testing.assert_array_equal(R, R_expected)  # exact: only 0/1 arithmetic involved
    np.testing.assert_array_equal(-R @ np.array([4.0, 0, 0]), [0, 0, 4])


def test_reference_projection_analytical_example():
    """X_w = (0, 0.5, -0.25) seen by the camera above.

    X_c = R (X_w - C) = R (-4, 0.5, -0.25) = (0.5, 0.25, 4).
    u = 800 * 0.5 / 4 + 320 = 420 ; v = 800 * 0.25 / 4 + 240 = 290 ; depth 4.
    """
    R = np.array([[0.0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    cam = Camera(0, 640, 480, K_DEFAULT, R, np.array([0.0, 0, 4]))
    uv, z = _reference_project(cam, np.array([[0.0, 0.5, -0.25]]))
    np.testing.assert_allclose(uv, [[420.0, 290.0]], rtol=0, atol=PIXEL_ATOL)
    np.testing.assert_allclose(z, [4.0], rtol=0, atol=1e-15)


def test_point_behind_camera_has_negative_depth_and_nan_projection():
    R = np.array([[0.0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    cam = Camera(0, 640, 480, K_DEFAULT, R, np.array([0.0, 0, 4]))
    uv, z = _reference_project(cam, np.array([[5.0, 0, 0]]))  # behind C=(4,0,0)
    assert z[0] == pytest.approx(-1.0)
    assert np.all(np.isnan(uv))


@pytest.mark.parametrize("height", [-2.0, 0.0, 1.5, 3.0])
def test_orbit_rotations_are_proper(make_cfg, height):
    cams = build_cameras(make_cfg(f"dataset.trajectory.height_m={height}")["dataset"])
    for cam in cams:
        R = cam.R_cw
        np.testing.assert_allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-12)
        np.testing.assert_allclose(R @ R.T, np.eye(3), rtol=0, atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_world_to_camera_and_centre_are_consistent(base_cfg):
    d = base_cfg["dataset"]["trajectory"]
    expected_C = circular_orbit_centers(d["num_cameras"], d["radius_m"], d["height_m"],
                                        np.array(d["target_m"]), np.array(d["world_up"]))
    for cam, C in zip(build_cameras(base_cfg["dataset"]), expected_C):
        np.testing.assert_allclose(cam.center_w, C, rtol=0, atol=1e-12)  # C = -R^T t
        np.testing.assert_allclose(cam.t_cw, -cam.R_cw @ C, rtol=0, atol=1e-12)  # t = -R C
        # The camera centre maps to the camera-frame origin.
        np.testing.assert_allclose(cam.R_cw @ C + cam.t_cw, 0.0, atol=1e-12)


def test_orbit_geometry(base_cfg):
    d = base_cfg["dataset"]["trajectory"]
    C = circular_orbit_centers(8, 4.0, 1.5, np.zeros(3), np.array([0, 0, 1.0]))
    np.testing.assert_allclose(np.hypot(C[:, 0], C[:, 1]), 4.0, atol=1e-12)
    np.testing.assert_allclose(C[:, 2], 1.5, atol=1e-12)
    np.testing.assert_allclose(C[0], [4.0, 0, 1.5], atol=1e-12)  # angle 0 on +X
    np.testing.assert_allclose(C[2], [0, 4.0, 1.5], atol=1e-12)  # 90 deg, counter-clockwise
    assert d["num_cameras"] == 8


def test_cameras_look_at_target_and_are_upright(base_cfg):
    target = np.array(base_cfg["dataset"]["trajectory"]["target_m"], dtype=float)
    up = np.array(base_cfg["dataset"]["trajectory"]["world_up"], dtype=float)
    for cam in build_cameras(base_cfg["dataset"]):
        C = cam.center_w
        # Optical axis (3rd row of R_cw) points from C to the target.
        direction = (target - C) / np.linalg.norm(target - C)
        np.testing.assert_allclose(cam.R_cw[2], direction, atol=1e-12)
        # Target projects onto the principal point with positive depth.
        uv, z = _reference_project(cam, target[None])
        assert z[0] > 0
        np.testing.assert_allclose(uv[0], [cam.cx, cam.cy], atol=PIXEL_ATOL)
        # A point slightly above the target (world up) appears higher in the image (smaller v).
        uv_up, _ = _reference_project(cam, (target + 0.1 * up)[None])
        assert uv_up[0, 1] < cam.cy
        # Camera x axis has no vertical component (no roll).
        assert abs(cam.R_cw[0] @ up) < 1e-12


def test_look_at_degenerate_cases_raise():
    with pytest.raises(ValueError):
        look_at_rotation(np.array([0, 0, 5.0]), np.zeros(3), np.array([0, 0, 1.0]))
    with pytest.raises(ValueError):
        look_at_rotation(np.zeros(3), np.zeros(3), np.array([0, 0, 1.0]))


def test_camera_from_dict_rejects_inconsistent_centre():
    R = np.eye(3)
    d = Camera(0, 640, 480, K_DEFAULT, R, np.array([0, 0, 4.0])).to_dict()
    d["C_w"] = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        Camera.from_dict(d)


def test_multi_ring_trajectory(make_cfg):
    cfg = make_cfg("dataset.trajectory.type=multi_ring", "dataset.trajectory.rings=[[4, 0.5, 0.0], [6, 2.5, 30.0]]")
    cams = build_cameras(cfg["dataset"])
    assert [c.camera_id for c in cams] == list(range(10))
    heights = np.array([c.center_w[2] for c in cams])
    np.testing.assert_allclose(heights, [0.5] * 4 + [2.5] * 6, atol=1e-12)
    np.testing.assert_allclose(np.hypot(*np.stack([c.center_w[:2] for c in cams]).T), 4.0, atol=1e-12)
    np.testing.assert_allclose(cams[4].center_w[:2], 4.0 * np.array([np.cos(np.radians(30)), np.sin(np.radians(30))]),
                               atol=1e-12)
    for cam in cams:
        np.testing.assert_allclose(cam.R_cw.T @ cam.R_cw, np.eye(3), atol=1e-12)
    with pytest.raises(ValueError):
        build_cameras(make_cfg("dataset.trajectory.type=multi_ring", "dataset.trajectory.rings=[]")["dataset"])
