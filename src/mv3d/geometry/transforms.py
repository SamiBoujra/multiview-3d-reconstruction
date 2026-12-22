"""Rigid transforms with explicit frame naming.

A pose ``(R_ab, t_ab)`` maps coordinates in frame *b* to frame *a*:
``X_a = R_ab @ X_b + t_ab``. Camera extrinsics are ``(R_cw, t_cw)``.

Pose perturbation (used by every Jacobian and optimiser in mv3d)
----------------------------------------------------------------
A 6-vector ``delta = (dtheta, dt)`` (rotation first, radians then metres)
updates a world-to-camera pose on the **left, in the camera frame**::

    R' = Exp(dtheta) @ R
    t' = Exp(dtheta) @ t + dt          =>  X_c' = Exp(dtheta) @ X_c + dt

so that at ``delta = 0``: ``dX_c/d(dtheta) = -[X_c]_x`` and ``dX_c/d(dt) = I``.
"""

from __future__ import annotations

import numpy as np

from mv3d.geometry.rotations import so3_exp


def transform_points(R: np.ndarray, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    """``X @ R.T + t`` for row-stored points ``(N, 3)``."""
    return np.asarray(X, dtype=np.float64) @ np.asarray(R).T + np.asarray(t)


def invert_pose(R_ab: np.ndarray, t_ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(R_ba, t_ba) = (R_ab^T, -R_ab^T t_ab)``."""
    return R_ab.T, -R_ab.T @ t_ab


def compose_poses(R_ab, t_ab, R_bc, t_bc) -> tuple[np.ndarray, np.ndarray]:
    """``T_ac = T_ab T_bc``: ``(R_ab R_bc, R_ab t_bc + t_ab)``."""
    return R_ab @ R_bc, R_ab @ t_bc + t_ab


def camera_center(R_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
    """``C_w = -R_cw^T t_cw``."""
    return -R_cw.T @ t_cw


def relative_pose(R_1w, t_1w, R_2w, t_2w) -> tuple[np.ndarray, np.ndarray]:
    """Pose of camera 1 expressed in camera 2: ``X_c2 = R_21 X_c1 + t_21``.

    ``R_21 = R_2w R_1w^T`` and ``t_21 = t_2w - R_21 t_1w``. This is the pose that
    the essential matrix ``E = [t_21]_x R_21`` encodes (``x2^T E x1 = 0``).
    """
    R_21 = R_2w @ R_1w.T
    return R_21, t_2w - R_21 @ t_1w


def pose_retract(R_cw: np.ndarray, t_cw: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply a left camera-frame perturbation ``delta = (dtheta, dt)`` (see module docstring)."""
    delta = np.asarray(delta, dtype=np.float64)
    dR = so3_exp(delta[:3])
    return dR @ R_cw, dR @ t_cw + delta[3:]
