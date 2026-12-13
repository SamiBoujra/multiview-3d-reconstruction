"""Dense (point x camera) views of a dataset's sparse observation list."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from mv3d.datasets.schema import MultiViewDataset


class DenseTracks(NamedTuple):
    uv: np.ndarray  # (N, V, 2) pixel coordinates, NaN where unobserved
    mask: np.ndarray  # (N, V) bool, observed
    is_outlier: np.ndarray  # (N, V) bool
    point_ids: np.ndarray  # (N,) row order = ds.points3d order
    camera_ids: np.ndarray  # (V,) column order = ds.cameras order


def dense_tracks(ds: MultiViewDataset, field: str = "uv") -> DenseTracks:
    """Scatter ``observations.<field>`` (``uv`` measured or ``uv_gt``) into (N, V, 2)."""
    if field not in ("uv", "uv_gt"):
        raise ValueError("field must be 'uv' or 'uv_gt'")
    o = ds.observations
    cam_ids = np.array([c.camera_id for c in ds.cameras])
    cols = np.searchsorted(cam_ids, o.camera_ids) if np.all(np.diff(cam_ids) > 0) else \
        np.array([int(np.where(cam_ids == c)[0][0]) for c in o.camera_ids])
    order = np.argsort(ds.point_ids, kind="stable")
    rows = order[np.searchsorted(ds.point_ids[order], o.point_ids)]
    N, V = ds.num_points, ds.num_cameras
    uv = np.full((N, V, 2), np.nan)
    mask = np.zeros((N, V), dtype=bool)
    outl = np.zeros((N, V), dtype=bool)
    uv[rows, cols] = getattr(o, field)
    mask[rows, cols] = True
    outl[rows, cols] = o.is_outlier
    return DenseTracks(uv, mask, outl, ds.point_ids.copy(), cam_ids)
