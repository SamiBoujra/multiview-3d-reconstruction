"""Similarity (Sim(3)) alignment of a reconstruction to ground truth.

A monocular reconstruction is only defined up to a similarity transform (7 DOF:
rotation, translation, scale), so poses and points are compared after aligning
the estimate to the ground truth.

Convention: ``X_gt ~= s * R @ X_est + t``. Applying the transform to a camera with
world-to-camera pose ``(R_cw, t_cw)`` gives (scaling the camera frame by ``s``)::

    R_cw' = R_cw @ R.T
    t_cw' = s * t_cw - R_cw' @ t

which keeps every projection unchanged (proof: ``R_cw' X' + t_cw' = s (R_cw X + t_cw)``).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Similarity(NamedTuple):
    s: float
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * np.asarray(X, float) @ self.R.T + self.t

    def apply_pose(self, R_cw: np.ndarray, t_cw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R_new = R_cw @ self.R.T
        return R_new, self.s * t_cw - R_new @ self.t


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Similarity:
    """Least-squares similarity ``dst ~= s R src + t`` (Umeyama 1991, reflection-safe).

    Minimises ``sum |dst_i - (s R src_i + t)|^2``. Needs >= 3 non-collinear points
    (>= 2 distinct points when only the scale/translation matter is not supported).
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError("umeyama needs two (N>=3, 3) arrays of equal shape")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    var_s = np.mean(np.sum(a * a, axis=1))
    if var_s <= 0:
        raise ValueError("source points are all identical")
    Sigma = b.T @ a / src.shape[0]
    U, d, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(d) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return Similarity(s, R, t)
