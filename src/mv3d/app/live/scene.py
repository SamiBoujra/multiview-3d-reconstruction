"""Scene helpers shared by the bundle builder and the live jobs (no Qt)."""

from __future__ import annotations

import numpy as np


def grey_values(points: np.ndarray, cams, images, depths, tol_m: float = 0.01) -> np.ndarray:
    """Grey value of each 3D point, read from the first view that sees it unoccluded.

    Visibility: the point projects inside the image and its depth agrees with the rendered depth of
    that pixel within ``tol_m``. Points visible in no view get 0. The rendered images are grey-level,
    so this is the true appearance of the surface (there is no colour in these scenes).
    """
    P = np.asarray(points, np.float64)
    out = np.zeros(len(P), np.uint8)
    done = np.zeros(len(P), bool)
    for cam, img, dep in zip(cams, images, depths):
        if done.all():
            break
        pr = cam.project(P)
        uv = np.rint(np.nan_to_num(pr.uv, nan=-1)).astype(int)
        h, w = img.shape
        inside = pr.in_front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & ~done
        k = np.flatnonzero(inside)
        if k.size == 0:
            continue
        zz = dep[uv[k, 1], uv[k, 0]]
        ok = np.isfinite(zz) & (np.abs(zz - pr.depth[k]) <= tol_m)
        k = k[ok]
        out[k] = img[uv[k, 1], uv[k, 0]]
        done[k] = True
    return out


def mesh_quads(faces) -> np.ndarray:
    """(F, 4, 3) corners of the scene rectangles (ground-truth surface)."""
    return np.stack([f.corners for f in faces]).astype(np.float32)
