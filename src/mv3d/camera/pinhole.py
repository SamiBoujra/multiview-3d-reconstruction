"""Production pinhole camera model (Phase 1).

Implemented independently of the synthetic generator's private reference
projection; the tests validate it against stored ground truth, against OpenCV
and against finite differences.

Pipeline (conventions in docs/coordinate_conventions.md)::

    X_c = R_cw X_w + t_cw                      world -> camera
    x_n = (X_c / Z_c, Y_c / Z_c)               perspective division (Z_c > 0)
    x_d = distort(x_n)                         Brown-Conrady, optional
    (u, v) = (fx x_d + cx, fy x_d' + cy)       zero-based, pixel centres at integers

Jacobians are returned per point with shape ``(N, 2, k)``:

* ``d_point``      w.r.t. the world point X_w            (k = 3)
* ``d_pose``       w.r.t. ``delta = (dtheta, dt)``, left camera-frame
                   perturbation (:func:`mv3d.geometry.transforms.pose_retract`)  (k = 6)
* ``d_intrinsics`` w.r.t. ``(fx, fy, cx, cy)``                   (k = 4)
* ``d_distortion`` w.r.t. ``(k1, k2, p1, p2, k3)``               (k = 5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from mv3d.camera.distortion import BrownConrady
from mv3d.geometry.rotations import hat


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_K(cls, K: np.ndarray, width: int, height: int) -> "Intrinsics":
        K = np.asarray(K, dtype=np.float64)
        if abs(K[0, 1]) > 0 or np.any(K[2] != [0, 0, 1]):
            raise ValueError("only zero-skew K with last row (0, 0, 1) is supported")
        return cls(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), int(width), int(height))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def K_inv(self) -> np.ndarray:
        return np.array([[1.0 / self.fx, 0.0, -self.cx / self.fx], [0.0, 1.0 / self.fy, -self.cy / self.fy],
                         [0.0, 0.0, 1.0]])

    def normalized_to_pixel(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.stack([self.fx * x[..., 0] + self.cx, self.fy * x[..., 1] + self.cy], axis=-1)

    def pixel_to_normalized(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        return np.stack([(uv[..., 0] - self.cx) / self.fx, (uv[..., 1] - self.cy) / self.fy], axis=-1)

    def in_image(self, uv: np.ndarray) -> np.ndarray:
        """``0 <= u <= width-1`` and ``0 <= v <= height-1`` (NaN -> False)."""
        uv = np.asarray(uv)
        with np.errstate(invalid="ignore"):
            return ((uv[..., 0] >= 0) & (uv[..., 0] <= self.width - 1)
                    & (uv[..., 1] >= 0) & (uv[..., 1] <= self.height - 1))


class Projection(NamedTuple):
    uv: np.ndarray  # (N, 2), NaN where not in front of the camera
    depth: np.ndarray  # (N,) camera-space Z
    in_front: np.ndarray  # (N,) bool, depth > min_depth


class ProjectionJacobians(NamedTuple):
    uv: np.ndarray
    depth: np.ndarray
    d_point: np.ndarray
    d_pose: np.ndarray
    d_intrinsics: np.ndarray
    d_distortion: np.ndarray | None


@dataclass(frozen=True)
class PinholeCamera:
    intrinsics: Intrinsics
    R_cw: np.ndarray
    t_cw: np.ndarray
    distortion: BrownConrady | None = None
    camera_id: int | None = field(default=None, compare=False)

    # --------------------------------------------------------------- creation
    @classmethod
    def from_dataset_camera(cls, cam, distortion: BrownConrady | None = None) -> "PinholeCamera":
        """Build from a :class:`mv3d.datasets.schema.Camera` (schema v1 is distortion-free)."""
        return cls(Intrinsics.from_K(cam.K, cam.width, cam.height), np.asarray(cam.R_cw, float),
                   np.asarray(cam.t_cw, float), distortion, cam.camera_id)

    def with_pose(self, R_cw: np.ndarray, t_cw: np.ndarray) -> "PinholeCamera":
        return PinholeCamera(self.intrinsics, R_cw, t_cw, self.distortion, self.camera_id)

    # ------------------------------------------------------------- properties
    @property
    def center(self) -> np.ndarray:
        return -self.R_cw.T @ self.t_cw

    @property
    def projection_matrix(self) -> np.ndarray:
        """``P = K [R | t]`` (3x4). Only exact when there is no distortion."""
        return self.intrinsics.K @ np.hstack([self.R_cw, self.t_cw[:, None]])

    def _distort(self, xn):
        return xn if self.distortion is None else self.distortion.distort(xn)

    # -------------------------------------------------------------- projection
    def world_to_camera(self, X_w: np.ndarray) -> np.ndarray:
        return np.asarray(X_w, dtype=np.float64) @ self.R_cw.T + self.t_cw

    def project(self, X_w: np.ndarray, min_depth: float = 0.0) -> Projection:
        X_c = self.world_to_camera(np.atleast_2d(X_w))
        z = X_c[:, 2]
        in_front = z > min_depth
        uv = np.full((X_c.shape[0], 2), np.nan)
        xn = X_c[in_front, :2] / z[in_front, None]
        uv[in_front] = self.intrinsics.normalized_to_pixel(self._distort(xn))
        return Projection(uv, z, in_front)

    def project_with_jacobians(self, X_w: np.ndarray) -> ProjectionJacobians:
        """Projection plus analytic Jacobians. All points must be in front of the camera."""
        X_c = self.world_to_camera(np.atleast_2d(X_w))
        x, y, z = X_c[:, 0], X_c[:, 1], X_c[:, 2]
        if np.any(z <= 0):
            raise ValueError("Jacobians requested for points with non-positive depth")
        n = X_c.shape[0]
        xn = X_c[:, :2] / z[:, None]
        J_pi = np.zeros((n, 2, 3))
        J_pi[:, 0, 0] = 1.0 / z
        J_pi[:, 1, 1] = 1.0 / z
        J_pi[:, 0, 2] = -x / z**2
        J_pi[:, 1, 2] = -y / z**2
        if self.distortion is None:
            xd, J_xn = xn, J_pi
        else:
            xd = self.distortion.distort(xn)
            J_xn = self.distortion.jacobian(xn) @ J_pi
        f = np.array([self.intrinsics.fx, self.intrinsics.fy])
        J_c = f[None, :, None] * J_xn  # d uv / d X_c, (n, 2, 3)
        d_point = J_c @ self.R_cw
        d_pose = np.concatenate([J_c @ -hat(X_c), J_c], axis=2)
        d_intr = np.zeros((n, 2, 4))
        d_intr[:, 0, 0], d_intr[:, 1, 1] = xd[:, 0], xd[:, 1]
        d_intr[:, 0, 2], d_intr[:, 1, 3] = 1.0, 1.0
        d_dist = None
        if self.distortion is not None:
            d_dist = f[None, :, None] * self.distortion.jacobian_params(xn)
        uv = self.intrinsics.normalized_to_pixel(xd)
        return ProjectionJacobians(uv, z, d_point, d_pose, d_intr, d_dist)

    # ----------------------------------------------------------- back-projection
    def normalized(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels -> undistorted normalised coordinates ``(x_n, converged)``."""
        xd = self.intrinsics.pixel_to_normalized(uv)
        if self.distortion is None:
            return xd, np.ones(xd.shape[:-1], dtype=bool)
        return self.distortion.undistort(xd)

    def bearings(self, uv: np.ndarray) -> np.ndarray:
        """Unit viewing directions in the **camera** frame, shape (N, 3)."""
        xn, _ = self.normalized(np.atleast_2d(uv))
        b = np.concatenate([xn, np.ones((xn.shape[0], 1))], axis=1)
        return b / np.linalg.norm(b, axis=1, keepdims=True)

    def rays_world(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ray origin (camera centre, (3,)) and unit directions in the world frame, (N, 3)."""
        return self.center, self.bearings(uv) @ self.R_cw

    def backproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """World points at camera-space **Z-depth** ``depth`` (not range along the ray)."""
        xn, _ = self.normalized(np.atleast_2d(uv))
        depth = np.asarray(depth, dtype=np.float64).reshape(-1)
        X_c = np.concatenate([xn, np.ones((xn.shape[0], 1))], axis=1) * depth[:, None]
        return (X_c - self.t_cw) @ self.R_cw


# ------------------------------------------------------------------ conventions
def corner_to_center_convention(uv: np.ndarray) -> np.ndarray:
    """Convert pixel coordinates whose origin is the image *corner* (ETH3D) to mv3d's
    convention (integer = pixel centre): subtract 0.5."""
    return np.asarray(uv, dtype=np.float64) - 0.5


def center_to_corner_convention(uv: np.ndarray) -> np.ndarray:
    return np.asarray(uv, dtype=np.float64) + 0.5
