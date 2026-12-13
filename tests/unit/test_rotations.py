import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mv3d.core.rng import stream_rng
from mv3d.geometry.rotations import (
    hat, matrix_to_quat, project_to_so3, quat_to_matrix, random_rotation, rotation_angle,
    rotation_error_deg, so3_exp, so3_log, vee,
)


def _proper(R, atol=1e-12):
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=atol)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=atol)


def test_hat_vee_cross():
    rng = stream_rng(0, "t")
    w, v = rng.standard_normal(3), rng.standard_normal(3)
    np.testing.assert_allclose(hat(w) @ v, np.cross(w, v), atol=1e-15)
    np.testing.assert_allclose(vee(hat(w)), w, atol=1e-15)


def test_exp_analytical_example():
    # 90 deg about +Z maps +X to +Y.
    R = so3_exp(np.array([0, 0, np.pi / 2]))
    np.testing.assert_allclose(R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.5, 2.0, np.pi - 1e-3,
                                   np.pi - 1e-5, np.pi - 1e-9, np.pi])
def test_exp_log_roundtrip_all_regimes(angle):
    rng = stream_rng(1, "axis")
    for _ in range(5):
        a = rng.standard_normal(3)
        w = a / np.linalg.norm(a) * angle
        R = so3_exp(w)
        _proper(R)
        w2 = so3_log(R)
        np.testing.assert_allclose(so3_exp(w2), R, atol=1e-14)
        assert np.linalg.norm(w2) == pytest.approx(angle, abs=1e-12)
        if angle < np.pi - 1e-6:  # at pi, w and -w are the same rotation
            np.testing.assert_allclose(w2, w, atol=1e-12 + 1e-12 * angle)


def test_exp_matches_opencv_rodrigues():
    rng = stream_rng(2, "rod")
    for _ in range(50):
        w = rng.uniform(-1.7, 1.7, 3)
        np.testing.assert_allclose(so3_exp(w), cv2.Rodrigues(w)[0], atol=1e-14)
        np.testing.assert_allclose(so3_log(so3_exp(w)), cv2.Rodrigues(so3_exp(w))[0].ravel(), atol=1e-12)


def test_batched_matches_single():
    W = stream_rng(3, "b").standard_normal((7, 3))
    Rb = so3_exp(W)
    for i in range(7):
        np.testing.assert_allclose(Rb[i], so3_exp(W[i]), atol=0)
    np.testing.assert_allclose(so3_log(Rb), np.stack([so3_log(R) for R in Rb]), atol=0)


def test_quaternion_order_is_wxyz_hamilton():
    q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # 90 deg about +Z
    np.testing.assert_allclose(quat_to_matrix(q), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)
    rng = stream_rng(4, "q")
    for _ in range(50):
        R = random_rotation(rng)
        q = matrix_to_quat(R)
        assert q[0] >= 0 and np.linalg.norm(q) == pytest.approx(1.0)
        np.testing.assert_allclose(quat_to_matrix(q), R, atol=1e-14)
        np.testing.assert_allclose(quat_to_matrix(-q), R, atol=1e-14)
        # SciPy is scalar-LAST (x, y, z, w): independent check of the order.
        np.testing.assert_allclose(Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix(), R, atol=1e-14)


def test_rotation_error_and_angle():
    Rz10 = so3_exp(np.array([0, 0, np.radians(10.0)]))
    assert rotation_error_deg(Rz10, np.eye(3)) == pytest.approx(10.0, abs=1e-12)
    assert rotation_error_deg(Rz10, Rz10) == pytest.approx(0.0, abs=1e-12)
    # Accurate for tiny angles (arccos would lose ~8 digits here).
    assert rotation_angle(so3_exp(np.array([1e-9, 0, 0]))) == pytest.approx(1e-9, rel=1e-6)


def test_project_to_so3():
    rng = stream_rng(5, "p")
    R = random_rotation(rng)
    np.testing.assert_allclose(project_to_so3(R), R, atol=1e-14)
    M = R + 1e-3 * rng.standard_normal((3, 3))
    _proper(project_to_so3(M))
    _proper(project_to_so3(-R))  # reflection input still yields a proper rotation


def test_random_rotation_deterministic_and_proper():
    a = random_rotation(stream_rng(6, "r"), size=10)
    b = random_rotation(stream_rng(6, "r"), size=10)
    np.testing.assert_array_equal(a, b)
    for R in a:
        _proper(R)
