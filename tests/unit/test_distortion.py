"""Brown-Conrady model: coefficient order and formula verified against OpenCV."""

import cv2
import numpy as np
import pytest

from mv3d.camera.distortion import BrownConrady
from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.core.rng import stream_rng
from mv3d.geometry.rotations import so3_exp

K = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])


def _points(n=300):
    rng = stream_rng(0, "dist")
    return np.column_stack([rng.uniform(-1.2, 1.2, n), rng.uniform(-0.9, 0.9, n), rng.uniform(2.5, 5.0, n)])


@pytest.mark.parametrize("coeffs", [
    [0.1, 0, 0, 0, 0],  # each coefficient alone pins the order down unambiguously
    [0, 0.05, 0, 0, 0],
    [0, 0, 0.01, 0, 0],
    [0, 0, 0, 0.01, 0],
    [0, 0, 0, 0, 0.02],
    [-0.28, 0.09, 0.001, -0.0015, -0.01],
    [0.12, -0.03, -0.002, 0.003, 0.0],
])
def test_projection_matches_opencv(coeffs):
    d = BrownConrady.from_array(coeffs)
    R, t = so3_exp(np.array([0.05, -0.1, 0.02])), np.array([0.1, -0.05, 0.2])
    cam = PinholeCamera(Intrinsics.from_K(K, 640, 480), R, t, d)
    X = _points()
    ref, _ = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, K, np.array(coeffs, dtype=np.float64))
    np.testing.assert_allclose(cam.project(X).uv, ref[:, 0], rtol=0, atol=1e-9)


def test_four_coefficient_form_means_k3_zero():
    a = BrownConrady.from_array([0.1, 0.01, 0.001, 0.002])
    assert a == BrownConrady(0.1, 0.01, 0.001, 0.002, 0.0)
    with pytest.raises(ValueError):
        BrownConrady.from_array([0.1, 0.2, 0.3])


@pytest.mark.parametrize("coeffs", [[-0.28, 0.09, 0.001, -0.0015, -0.01], [0.12, -0.03, -0.002, 0.003, 0.0]])
def test_undistortion_inverts_and_matches_opencv(coeffs):
    d = BrownConrady.from_array(coeffs)
    rng = stream_rng(1, "und")
    xn = np.column_stack([rng.uniform(-0.4, 0.4, 500), rng.uniform(-0.3, 0.3, 500)])
    xd = d.distort(xn)
    xu, ok = d.undistort(xd)
    assert ok.all()
    np.testing.assert_allclose(xu, xn, atol=1e-13)
    uv = xd * 800 + [320, 240]
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-15)
    ref = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, np.array(coeffs), criteria=crit)[:, 0]
    np.testing.assert_allclose(xu, ref, atol=1e-10)


def test_identity_distortion():
    d = BrownConrady()
    x = np.array([[0.3, -0.2]])
    assert d.is_identity
    np.testing.assert_array_equal(d.distort(x), x)
    np.testing.assert_array_equal(d.undistort(x)[0], x)
