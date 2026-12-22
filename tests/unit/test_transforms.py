import numpy as np

from mv3d.core.rng import stream_rng
from mv3d.geometry.rotations import random_rotation, so3_exp
from mv3d.geometry.transforms import (
    camera_center, compose_poses, invert_pose, pose_retract, relative_pose, transform_points,
)


def test_invert_and_compose_are_consistent():
    rng = stream_rng(0, "tf")
    R, t = random_rotation(rng), rng.standard_normal(3)
    Ri, ti = invert_pose(R, t)
    Rc, tc = compose_poses(R, t, Ri, ti)
    np.testing.assert_allclose(Rc, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(tc, 0, atol=1e-14)
    np.testing.assert_allclose(camera_center(R, t), ti, atol=1e-14)


def test_relative_pose_maps_camera1_to_camera2(base_cfg):
    from mv3d.datasets.synthetic import build_cameras
    c1, c2 = build_cameras(base_cfg["dataset"])[:2]
    R21, t21 = relative_pose(c1.R_cw, c1.t_cw, c2.R_cw, c2.t_cw)
    X = stream_rng(1, "pts").uniform(-1, 1, (20, 3))
    Xc1 = transform_points(c1.R_cw, c1.t_cw, X)
    Xc2 = transform_points(c2.R_cw, c2.t_cw, X)
    np.testing.assert_allclose(transform_points(R21, t21, Xc1), Xc2, atol=1e-13)


def test_retract_is_left_perturbation_in_camera_frame():
    rng = stream_rng(2, "ret")
    R, t = random_rotation(rng), rng.standard_normal(3)
    d = 1e-2 * rng.standard_normal(6)
    R2, t2 = pose_retract(R, t, d)
    X = rng.standard_normal((5, 3))
    Xc = transform_points(R, t, X)
    np.testing.assert_allclose(transform_points(R2, t2, X), Xc @ so3_exp(d[:3]).T + d[3:], atol=1e-13)
    R0, t0 = pose_retract(R, t, np.zeros(6))
    np.testing.assert_array_equal(R0, R)
    np.testing.assert_array_equal(t0, t)
