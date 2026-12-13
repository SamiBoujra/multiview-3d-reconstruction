"""Analytic Jacobians vs central finite differences.

Tolerance: with step h, central differences have truncation error O(h^2 |f'''|)
and rounding error O(eps |f| / h). For |uv| ~ 1e3 px, h = 1e-6 gives rounding
~2e-7 px per unit parameter, while Jacobian entries are O(1e1 - 1e3). A relative
tolerance of 1e-6 plus an absolute 1e-5 is therefore ~2 orders above the expected
numerical error and far below any formula mistake (which would be O(1) relative).
"""

import numpy as np
import pytest

from mv3d.camera.distortion import BrownConrady
from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.core.rng import stream_rng
from mv3d.geometry.rotations import so3_exp
from mv3d.geometry.transforms import pose_retract

RTOL, ATOL = 1e-6, 1e-5


def _fd(f, x0, h):
    cols = []
    for k in range(x0.size):
        d = np.zeros_like(x0)
        d[k] = h
        cols.append((f(x0 + d) - f(x0 - d)) / (2 * h))
    return np.stack(cols, axis=-1)


def _camera(dist):
    R, t = so3_exp(np.array([0.3, -0.2, 0.1])), np.array([0.2, -0.1, 4.0])
    return PinholeCamera(Intrinsics(810.0, 790.0, 321.0, 239.0, 640, 480), R, t, dist)


@pytest.mark.parametrize("dist", [None, BrownConrady(-0.25, 0.08, 1e-3, -2e-3, -0.01)])
def test_projection_jacobians(dist):
    cam = _camera(dist)
    X = stream_rng(0, "jac").uniform(-0.8, 0.8, (25, 3))
    pj = cam.project_with_jacobians(X)
    for i in range(X.shape[0]):
        Jp = _fd(lambda x: cam.project(x[None]).uv[0], X[i], 1e-6)
        np.testing.assert_allclose(pj.d_point[i], Jp, rtol=RTOL, atol=ATOL)

        def f_pose(d):
            R, t = pose_retract(cam.R_cw, cam.t_cw, d)
            return cam.with_pose(R, t).project(X[i][None]).uv[0]

        np.testing.assert_allclose(pj.d_pose[i], _fd(f_pose, np.zeros(6), 1e-7), rtol=RTOL, atol=ATOL)

        def f_intr(k):
            c = PinholeCamera(Intrinsics(*k, 640, 480), cam.R_cw, cam.t_cw, dist)
            return c.project(X[i][None]).uv[0]

        k0 = np.array([cam.intrinsics.fx, cam.intrinsics.fy, cam.intrinsics.cx, cam.intrinsics.cy])
        np.testing.assert_allclose(pj.d_intrinsics[i], _fd(f_intr, k0, 1e-4), rtol=RTOL, atol=ATOL)
        if dist is not None:
            def f_dist(c):
                return PinholeCamera(cam.intrinsics, cam.R_cw, cam.t_cw, BrownConrady(*c)).project(X[i][None]).uv[0]

            np.testing.assert_allclose(pj.d_distortion[i], _fd(f_dist, dist.as_array(), 1e-7), rtol=RTOL, atol=ATOL)


def test_distortion_jacobian_wrt_normalized_coordinates():
    d = BrownConrady(-0.25, 0.08, 1e-3, -2e-3, -0.01)
    xs = stream_rng(1, "dj").uniform(-0.4, 0.4, (30, 2))
    J = d.jacobian(xs)
    for i, x in enumerate(xs):
        np.testing.assert_allclose(J[i], _fd(lambda v: d.distort(v), x, 1e-7), rtol=1e-7, atol=1e-9)


def test_jacobians_refuse_points_behind_camera():
    cam = _camera(None)
    with pytest.raises(ValueError):
        cam.project_with_jacobians(np.array([[0.0, 0.0, -10.0]]) @ cam.R_cw)  # far behind
