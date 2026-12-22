"""Geometric error metrics (units in the function names / docstrings)."""

from __future__ import annotations

import numpy as np

from mv3d.geometry.rotations import rotation_error_deg  # noqa: F401  (re-exported)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between vectors (degrees), via atan2(|a x b|, a.b) for accuracy at 0 and 180."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def translation_direction_error_deg(t_est: np.ndarray, t_gt: np.ndarray) -> np.ndarray:
    """Angle between translation directions (scale-free; sign matters). Degrees."""
    return angle_between_deg(t_est, t_gt)


def camera_center_error_m(R_est, t_est, R_gt, t_gt) -> float:
    """Euclidean distance between camera centres C = -R^T t (metres)."""
    return float(np.linalg.norm(-R_est.T @ t_est + R_gt.T @ t_gt))


def point_errors_m(X_est: np.ndarray, X_gt: np.ndarray) -> np.ndarray:
    """Per-point Euclidean error (metres); NaN propagates for failed points."""
    return np.linalg.norm(X_est - X_gt, axis=-1)


def rmse(e: np.ndarray) -> float:
    """Root mean square of the finite entries (NaN if none)."""
    e = np.asarray(e, dtype=np.float64)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e**2))) if e.size else float("nan")
