"""Dominant scene planes from sparse 3D points (sequential RANSAC + least-squares refit).

Used to choose extra sweep directions for plane-sweep stereo (Gallup et al. CVPR 2007):
the normals of the largest planes found in the SfM points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray  # (3,) unit
    offset: float  # plane n^T X = offset
    inliers: np.ndarray  # (N,) bool over the input points


def _fit(X: np.ndarray) -> tuple[np.ndarray, float]:
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
    n = Vt[-1]
    return n, float(n @ c)


def dominant_planes(points: np.ndarray, num: int, threshold: float, rng: np.random.Generator,
                    iterations: int = 2000, min_inliers: int = 50) -> list[Plane]:
    """Up to ``num`` planes, largest first; each refitted on its inliers by SVD.

    A point belongs to at most one plane (inliers of a found plane are removed
    before searching the next one).
    """
    X = np.asarray(points, float)
    X = X[np.all(np.isfinite(X), axis=1)]
    remaining = np.ones(len(X), bool)
    planes: list[Plane] = []
    for _ in range(int(num)):
        idx = np.flatnonzero(remaining)
        if idx.size < max(3, min_inliers):
            break
        Y = X[idx]
        best_n, best_cnt, best_d = None, -1, 0.0
        for _ in range(int(iterations)):
            s = Y[rng.choice(len(Y), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            d = n @ s[0]
            cnt = int(np.sum(np.abs(Y @ n - d) < threshold))
            if cnt > best_cnt:
                best_n, best_cnt, best_d = n, cnt, d
        if best_n is None or best_cnt < min_inliers:
            break
        inl = np.abs(Y @ best_n - best_d) < threshold
        for _ in range(3):  # refit, re-select
            n, d = _fit(Y[inl])
            inl = np.abs(Y @ n - d) < threshold
        mask = np.zeros(len(X), bool)
        mask[idx[inl]] = True
        planes.append(Plane(n, d, mask))
        remaining &= ~mask
    return planes


def orient_towards(plane: Plane, point: np.ndarray) -> Plane:
    """Flip the plane so that ``point`` (e.g. the mean camera centre) is on its positive side."""
    if plane.normal @ np.asarray(point, float) - plane.offset < 0:
        return Plane(-plane.normal, -plane.offset, plane.inliers)
    return plane
