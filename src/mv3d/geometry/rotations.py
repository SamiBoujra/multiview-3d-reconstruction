"""Rotations: SO(3) exponential/logarithm, quaternions, error metrics.

Conventions
-----------
* Rotation vectors (axis-angle) ``w`` have angle ``|w|`` in radians about the
  unit axis ``w/|w|``, right-hand rule; ``exp(w)`` equals OpenCV's Rodrigues.
* ``hat(w) @ v == cross(w, v)``.
* Quaternions are **Hamilton, scalar-first ``(w, x, y, z)``** (same as COLMAP
  ``images.txt`` and Eigen's constructor; SciPy uses scalar-last, beware). The
  canonical sign returned by :func:`matrix_to_quat` has ``w >= 0``.
* All functions accept a single item or a leading batch dimension.
"""

from __future__ import annotations

import numpy as np

_EPS_SMALL = 1e-8  # below this angle (rad) Taylor expansions are used


def hat(w: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix(es) ``[w]_x`` with ``[w]_x v = w x v``. Shape (...,3) -> (...,3,3)."""
    w = np.asarray(w, dtype=np.float64)
    O = np.zeros(w.shape[:-1] + (3, 3))
    O[..., 0, 1], O[..., 0, 2] = -w[..., 2], w[..., 1]
    O[..., 1, 0], O[..., 1, 2] = w[..., 2], -w[..., 0]
    O[..., 2, 0], O[..., 2, 1] = -w[..., 1], w[..., 0]
    return O


def vee(W: np.ndarray) -> np.ndarray:
    """Inverse of :func:`hat` (uses the antisymmetric part)."""
    W = np.asarray(W, dtype=np.float64)
    return 0.5 * np.stack([W[..., 2, 1] - W[..., 1, 2], W[..., 0, 2] - W[..., 2, 0], W[..., 1, 0] - W[..., 0, 1]], -1)


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula ``R = I + a [w]_x + b [w]_x^2``, a = sin t / t, b = (1 - cos t) / t^2.

    Second-order Taylor series below ``1e-8`` rad keeps full float64 accuracy.
    """
    w = np.asarray(w, dtype=np.float64)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    W = hat(w)
    small = th < _EPS_SMALL
    th_safe = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th**2 / 6.0, np.sin(th_safe) / th_safe)
    b = np.where(small, 0.5 - th**2 / 24.0, (1.0 - np.cos(th_safe)) / th_safe**2)
    return np.eye(3) + a * W + b * (W @ W)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of ``R`` with angle in [0, pi].

    Uses the trace formula away from 0 and pi, a Taylor expansion near 0, and the
    symmetric part ``(R + R^T)/2 = I + (1 - cos t) a a^T`` near pi (where the
    antisymmetric part vanishes and the trace formula is ill-conditioned).
    """
    R = np.asarray(R, dtype=np.float64)
    single = R.ndim == 2
    Rb = R[None] if single else R
    out = np.empty(Rb.shape[:-2] + (3,))
    cos_t = np.clip((np.trace(Rb, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    v = vee(Rb)  # = sin(t) * axis
    sin_t = np.linalg.norm(v, axis=-1)
    # atan2 is well conditioned at every angle (arccos loses ~half the digits near 0 and pi).
    th = np.arctan2(sin_t, cos_t)
    for idx in np.ndindex(Rb.shape[:-2]):
        t = th[idx]
        if t < 1e-6:
            out[idx] = v[idx] * (1.0 + t**2 / 6.0)  # t / sin t ~ 1 + t^2/6
        elif t < np.pi - 1e-4:
            out[idx] = v[idx] * (t / sin_t[idx])
        else:
            S = (Rb[idx] + Rb[idx].T) / 2.0
            B = (S - cos_t[idx] * np.eye(3)) / (1.0 - cos_t[idx])  # = a a^T
            k = int(np.argmax(np.diag(B)))
            axis = B[:, k] / np.sqrt(B[k, k])
            if axis @ v[idx] < 0:  # resolve the sign with the (small) antisymmetric part
                axis = -axis
            out[idx] = axis * t
    return out[0] if single else out


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Hamilton quaternion ``(w, x, y, z)`` (normalised internally) -> rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> Hamilton ``(w, x, y, z)`` with ``w >= 0`` (Shepperd's method)."""
    R = np.asarray(R, dtype=np.float64)
    single = R.ndim == 2
    Rb = R[None] if single else R
    q = np.empty(Rb.shape[:-2] + (4,))
    for idx in np.ndindex(Rb.shape[:-2]):
        m = Rb[idx]
        tr = np.trace(m)
        cand = np.array([tr, m[0, 0], m[1, 1], m[2, 2]])
        k = int(np.argmax(cand))
        if k == 0:
            s = 2.0 * np.sqrt(1.0 + tr)
            v = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif k == 1:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            v = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif k == 2:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            v = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            v = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        v = np.asarray(v)
        v /= np.linalg.norm(v)
        q[idx] = -v if v[0] < 0 else v
    return q[0] if single else q


def rotation_angle(R: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) of ``R``, computed as ``|log R|`` (accurate at small angles,
    unlike ``arccos((tr R - 1)/2)`` whose derivative diverges at 0)."""
    return np.linalg.norm(so3_log(R), axis=-1)


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    """Geodesic distance ``angle(R_est^T R_gt)`` in degrees."""
    return np.degrees(rotation_angle(np.swapaxes(R_est, -1, -2) @ R_gt))


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation in Frobenius norm: ``U diag(1, 1, det(U V^T)) V^T``."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    D = np.ones(U.shape[:-2] + (3,))
    D[..., 2] = np.sign(np.linalg.det(U @ Vt))
    return (U * D[..., None, :]) @ Vt


def random_rotation(rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """Haar-uniform random rotation(s): normalised 4D Gaussian quaternion."""
    q = rng.standard_normal((4,) if size is None else (size, 4))
    return quat_to_matrix(q)
