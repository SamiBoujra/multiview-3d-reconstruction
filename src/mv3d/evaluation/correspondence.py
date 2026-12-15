"""Ground-truth evaluation of matches and tracks on rendered scenes.

A match ``(uv_i, uv_j)`` is *correct* if the scene point seen at ``uv_i`` in view i is
visible in view j (not background, in front, inside the image, not occluded) and
projects within ``threshold_px`` of ``uv_j``. The residual ``uv_j - transfer(uv_i)``
of correct matches measures keypoint localisation error (and any systematic offset
in the keypoint coordinate convention).

A track is *consistent* if every observation is a correct match of its first
observation. Its ground-truth 3D point is the exact surface point seen by its first
observation.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mv3d.datasets.rendered import Face, ray_face_hit, transfer
from mv3d.camera.pinhole import PinholeCamera


def match_residuals(faces: Sequence[Face], cam_i: PinholeCamera, cam_j: PinholeCamera, uv_i: np.ndarray,
                    uv_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(residual (M, 2) = uv_j - GT transfer, transferable (M,) bool)``; residual NaN if not transferable."""
    gt, vis = transfer(faces, cam_i, cam_j, uv_i)
    res = np.where(vis[:, None], uv_j - gt, np.nan)
    return res, vis


def match_correct(faces, cam_i, cam_j, uv_i, uv_j, threshold_px: float) -> np.ndarray:
    res, vis = match_residuals(faces, cam_i, cam_j, uv_i, uv_j)
    return vis & (np.linalg.norm(np.nan_to_num(res, nan=np.inf), axis=1) <= threshold_px)


def track_ground_truth(faces: Sequence[Face], cameras: Sequence[PinholeCamera], uv: np.ndarray, mask: np.ndarray,
                       threshold_px: float) -> tuple[np.ndarray, np.ndarray]:
    """``(X_gt (T, 3), consistent (T,))`` for tracks ``uv (T, V, 2)``, ``mask (T, V)``."""
    T, V = mask.shape
    first = np.argmax(mask, axis=1)
    X = np.full((T, 3), np.nan)
    ok = np.ones(T, bool)
    for v in range(V):
        rows = np.flatnonzero(first == v)
        if rows.size == 0:
            continue
        X[rows], fid, _ = ray_face_hit(faces, cameras[v], uv[rows, v])
        ok[rows] &= fid >= 0
        for w in range(V):
            if w == v:
                continue
            r = rows[mask[rows, w]]
            if r.size:
                ok[r] &= match_correct(faces, cameras[v], cameras[w], uv[r, v], uv[r, w], threshold_px)
    return X, ok
