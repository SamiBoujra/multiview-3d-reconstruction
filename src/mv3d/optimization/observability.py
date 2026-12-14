"""Local observability of bundle-adjustment parameters (rank of the Jacobian).

At a noise-free solution the Gauss-Newton Hessian ``J^T J`` of the reprojection
error is the Fisher information (up to ``1/sigma^2``). Directions in its null space
cannot be determined from the images at all. For a calibrated monocular
reconstruction the null space has dimension 7 (the similarity gauge: rotation,
translation, scale); every additional null direction is a genuine ambiguity of the
camera configuration (a *critical* configuration).

The analysis uses the full dense Jacobian, so it is meant for small synthetic
problems (tens of cameras, hundreds of points).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mv3d.camera.pinhole import PinholeCamera


def full_jacobian(cameras: Sequence[PinholeCamera], points: np.ndarray, cam_idx: np.ndarray,
                  pt_idx: np.ndarray, with_intrinsics: bool = False) -> np.ndarray:
    """Dense Jacobian ``(2M, 6C + 3N [+ 4])``: poses, points, then shared ``(fx, fy, cx, cy)``."""
    C, N, M = len(cameras), points.shape[0], len(cam_idx)
    D = 6 * C + 3 * N + (4 if with_intrinsics else 0)
    J = np.zeros((M, 2, D))
    for c in range(C):
        m = np.flatnonzero(cam_idx == c)
        if m.size == 0:
            continue
        pj = cameras[c].project_with_jacobians(points[pt_idx[m]])
        J[m, :, 6 * c:6 * c + 6] = pj.d_pose
        for k in range(3):
            J[m, :, 6 * C + 3 * pt_idx[m] + k] = pj.d_point[:, :, k]
        if with_intrinsics:
            J[m, :, 6 * C + 3 * N:] = pj.d_intrinsics
    return J.reshape(2 * M, D)


def null_space_dimension(J: np.ndarray, rel_tol: float = 1e-9) -> tuple[int, np.ndarray, np.ndarray]:
    """Number of singular values of the column-normalised ``J`` below ``rel_tol * s_max``.

    Columns are scaled to unit norm first, so the result does not depend on the units
    of the parameters (radians, metres, pixels). Returns ``(nullity, singular values,
    right singular vectors of the null space in the *unscaled* parameters)``.
    """
    norms = np.linalg.norm(J, axis=0)
    norms[norms == 0] = 1.0
    Js = J / norms
    _, s, Vt = np.linalg.svd(Js, full_matrices=False)
    null = s < rel_tol * s[0]
    vecs = (Vt[null] / norms).T
    vecs /= np.linalg.norm(vecs, axis=0, keepdims=True)
    return int(null.sum()), s, vecs
