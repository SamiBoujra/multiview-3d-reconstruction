"""Depth-map fusion by multi-view geometric consistency (as in Gipuma / COLMAP).

For a pixel ``p`` of view ``i`` with depth ``z_i(p)``, back-project ``X``. In every
neighbour ``j``, project ``X`` to ``q``, read ``z_j`` at the nearest pixel ``q'`` and
back-project ``X_j`` from ``(q', z_j(q'))``. The neighbour agrees when

* ``|z_j(q') - Z_j(X)| / Z_j(X) <= max_rel_depth`` (depth agreement), and
* ``X_j`` projects back into view ``i`` within ``max_reproj_px`` of ``p``.

A pixel is kept when at least ``min_consistent`` neighbours agree. Its fused point is
the mean of ``X`` and the agreeing ``X_j``. Points from different reference views are
not merged; :func:`voxel_downsample` removes the duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mv3d.camera.pinhole import PinholeCamera


@dataclass
class FusedCloud:
    points: np.ndarray  # (N, 3)
    num_consistent: np.ndarray  # (N,) agreeing neighbours
    view: np.ndarray  # (N,) reference view of each point
    intensity: np.ndarray  # (N,) reference image value (for display)


def _sample_nearest(img: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, W = img.shape
    u = np.rint(uv[:, 0])
    v = np.rint(uv[:, 1])
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    out = np.full(len(uv), np.nan)
    ui, vi = u[ok].astype(int), v[ok].astype(int)
    out[ok] = img[vi, ui]
    q = np.column_stack([u, v])
    return out, q


def fuse_depth_maps(cams: list[PinholeCamera], depths: list[np.ndarray], neighbors: list[list[int]],
                    images: list[np.ndarray] | None = None, min_consistent: int = 2, max_rel_depth: float = 0.01,
                    max_reproj_px: float = 1.0) -> FusedCloud:
    """Fuse the depth maps (NaN = none) of ``cams`` (see module docstring)."""
    if len(cams) != len(depths) or len(neighbors) != len(cams):
        raise ValueError("cams, depths and neighbors must have the same length")
    pts, cnts, views, vals = [], [], [], []
    for i, (cam, D) in enumerate(zip(cams, depths)):
        H, W = D.shape
        vv, uu = np.nonzero(np.isfinite(D))
        if uu.size == 0:
            continue
        uv = np.column_stack([uu, vv]).astype(float)
        X = cam.backproject(uv, D[vv, uu])
        acc = X.copy()
        cnt = np.zeros(len(X), int)
        for j in neighbors[i]:
            cj, Dj = cams[j], depths[j]
            p = cj.project(X)
            zj, q = _sample_nearest(Dj, p.uv)
            with np.errstate(invalid="ignore", divide="ignore"):
                depth_ok = np.abs(zj - p.depth) <= max_rel_depth * p.depth
            Xj = np.full_like(X, np.nan)
            ok = depth_ok & p.in_front
            if ok.any():
                Xj[ok] = cj.backproject(q[ok], zj[ok])
                back = cam.project(Xj[ok]).uv
                err = np.linalg.norm(back - uv[ok], axis=1)
                good = np.zeros(len(X), bool)
                good[np.flatnonzero(ok)[err <= max_reproj_px]] = True
                acc[good] += Xj[good]
                cnt += good
        keep = cnt >= min_consistent
        pts.append(acc[keep] / (1 + cnt[keep])[:, None])
        cnts.append(cnt[keep])
        views.append(np.full(int(keep.sum()), i))
        vals.append(images[i][vv[keep], uu[keep]].astype(np.float32) if images is not None
                    else np.zeros(int(keep.sum()), np.float32))
    if not pts:
        return FusedCloud(np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32))
    return FusedCloud(np.concatenate(pts), np.concatenate(cnts), np.concatenate(views), np.concatenate(vals))


def voxel_downsample(points: np.ndarray, voxel: float, values: np.ndarray | None = None):
    """Mean point (and value) per occupied voxel of edge ``voxel``."""
    P = np.asarray(points, float)
    if len(P) == 0:
        return P, (values if values is not None else None)
    key = np.floor(P / voxel).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, P)
    out /= counts[:, None]
    if values is None:
        return out, None
    v = np.zeros(len(counts))
    np.add.at(v, inv, np.asarray(values, float))
    return out, v / counts
