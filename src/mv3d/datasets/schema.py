"""In-memory data model for multi-view datasets (schema version 1).

Conventions (see docs/coordinate_conventions.md for the full statement):

* Column-vector mathematics; points are stored row-wise as ``(N, 3)`` arrays
  and transformed as ``(R @ X.T).T + t``.
* Camera frame: X right, Y down, Z forward (optical axis).
* Extrinsics are **world-to-camera**: ``X_c = R_cw @ X_w + t_cw``.
  Camera centre ``C_w = -R_cw.T @ t_cw``; equivalently ``t_cw = -R_cw @ C_w``.
* Intrinsics in pixels, world coordinates in metres.
* Pixel coordinates are zero-based; integer ``(u, v)`` is the *centre* of pixel
  (column u, row v). ``u`` grows to the right, ``v`` grows downwards.
* Image size is stored explicitly as ``width`` (columns) and ``height`` (rows).
* No quaternions are stored in schema v1. If introduced, the order will be
  documented explicitly (planned: Hamilton, ``(w, x, y, z)``, as in COLMAP).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0.0"

CONVENTIONS: dict[str, str] = {
    "math": "column vectors; row-stored points are transformed as (R @ X.T).T + t",
    "camera_frame": "X right, Y down, Z forward (optical axis)",
    "extrinsics": "world-to-camera: X_c = R_cw @ X_w + t_cw",
    "camera_centre": "C_w = -R_cw.T @ t_cw ; t_cw = -R_cw @ C_w",
    "visibility_depth": "a point is a visibility candidate only if Z_c > min_depth_m (>= 0)",
    "intrinsics_unit": "pixels",
    "world_unit": "metres",
    "pixel_coordinates": "zero-based; integer (u, v) is the centre of pixel (col u, row v); u right, v down",
    "image_bounds": "observation kept iff 0 <= u <= width-1 and 0 <= v <= height-1 (noise-free projection)",
    "image_size": "stored explicitly as width (columns) and height (rows)",
    "projection": "u = fx * X_c / Z_c + cx ; v = fy * Y_c / Z_c + cy (no skew, no distortion)",
    "quaternions": "not used in schema v1",
    "visibility_model": "geometric only (frustum + positive depth); NO occlusion / self-occlusion modelling",
}


@dataclass(frozen=True)
class Camera:
    """A pinhole camera with world-to-camera extrinsics."""

    camera_id: int
    width: int
    height: int
    K: np.ndarray  # (3, 3) intrinsic matrix, pixels
    R_cw: np.ndarray  # (3, 3) world-to-camera rotation
    t_cw: np.ndarray  # (3,) world-to-camera translation, metres

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def center_w(self) -> np.ndarray:
        """Camera centre in world coordinates, C_w = -R_cw.T @ t_cw."""
        return -self.R_cw.T @ self.t_cw

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": int(self.camera_id),
            "model": "PINHOLE",
            "width": int(self.width),
            "height": int(self.height),
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "K": self.K.tolist(),
            "R_cw": self.R_cw.tolist(),
            "t_cw": self.t_cw.tolist(),
            "C_w": self.center_w.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Camera":
        cam = cls(
            camera_id=int(d["camera_id"]),
            width=int(d["width"]),
            height=int(d["height"]),
            K=np.asarray(d["K"], dtype=np.float64),
            R_cw=np.asarray(d["R_cw"], dtype=np.float64),
            t_cw=np.asarray(d["t_cw"], dtype=np.float64),
        )
        if "C_w" in d:
            # The stored centre is redundant; it must agree with R_cw, t_cw.
            stored = np.asarray(d["C_w"], dtype=np.float64)
            if not np.allclose(stored, cam.center_w, rtol=0.0, atol=1e-9):
                raise ValueError(f"camera {cam.camera_id}: stored C_w inconsistent with -R_cw.T @ t_cw")
        return cam


@dataclass
class Observations:
    """Sparse list of 2D observations, one row per (camera, point) pair.

    Rows are sorted by ``(camera_id, point_id)``.
    """

    camera_ids: np.ndarray  # (M,) int32
    point_ids: np.ndarray  # (M,) int64
    uv_gt: np.ndarray  # (M, 2) float64, noise-free projection of the GT point
    uv: np.ndarray  # (M, 2) float64, "measured": uv_gt + noise, or outlier position
    is_outlier: np.ndarray  # (M,) bool
    depth: np.ndarray  # (M,) float64, camera-space Z of the GT point, metres

    def __len__(self) -> int:
        return int(self.camera_ids.shape[0])


@dataclass
class MultiViewDataset:
    cameras: list[Camera]
    point_ids: np.ndarray  # (N,) int64; row i of points3d has id point_ids[i]
    points3d: np.ndarray  # (N, 3) float64, world frame, metres
    observations: Observations
    geometric_visibility: np.ndarray  # (C, N) bool: positive depth and inside image
    visibility: np.ndarray  # (C, N) bool: geometric_visibility minus dropout
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_cameras(self) -> int:
        return len(self.cameras)

    @property
    def num_points(self) -> int:
        return int(self.points3d.shape[0])

    def camera_index(self) -> dict[int, int]:
        return {c.camera_id: i for i, c in enumerate(self.cameras)}

    def point_index(self) -> dict[int, int]:
        return {int(p): i for i, p in enumerate(self.point_ids)}


def rotation_errors(R: np.ndarray) -> tuple[float, float]:
    """Return (max |R^T R - I|, |det R - 1|)."""
    orth = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det = float(abs(np.linalg.det(R) - 1.0))
    return orth, det


def _index_of(ids: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Positions of ``query`` values inside the unique array ``ids`` (all must be present)."""
    order = np.argsort(ids, kind="stable")
    return order[np.searchsorted(ids[order], query)].astype(np.int64)


def validate_dataset(ds: MultiViewDataset, atol: float = 1e-9) -> None:
    """Raise ``ValueError`` listing every structural or geometric inconsistency."""
    errors: list[str] = []
    C, N = ds.num_cameras, ds.num_points
    obs = ds.observations
    M = len(obs)

    if ds.points3d.shape != (N, 3):
        errors.append(f"points3d shape {ds.points3d.shape} != ({N}, 3)")
    if ds.point_ids.shape != (N,):
        errors.append(f"point_ids shape {ds.point_ids.shape} != ({N},)")
    if len(np.unique(ds.point_ids)) != N:
        errors.append("point_ids are not unique")
    cam_ids = [c.camera_id for c in ds.cameras]
    if len(set(cam_ids)) != C:
        errors.append("camera_ids are not unique")
    for name in ("geometric_visibility", "visibility"):
        arr = getattr(ds, name)
        if arr.shape != (C, N) or arr.dtype != np.bool_:
            errors.append(f"{name} must be bool ({C}, {N}), got {arr.dtype} {arr.shape}")
    if np.any(ds.visibility & ~ds.geometric_visibility):
        errors.append("visibility contains entries that are not geometrically visible")

    for arr_name, shape in (("camera_ids", (M,)), ("point_ids", (M,)), ("uv_gt", (M, 2)),
                            ("uv", (M, 2)), ("is_outlier", (M,)), ("depth", (M,))):
        if getattr(obs, arr_name).shape != shape:
            errors.append(f"observations.{arr_name} shape {getattr(obs, arr_name).shape} != {shape}")

    if not errors:
        if not np.all(np.isin(obs.camera_ids, cam_ids)):
            errors.append("observation references unknown camera_id")
        if not np.all(np.isin(obs.point_ids, ds.point_ids)):
            errors.append("observation references unknown point_id")
    if not errors:
        rows = _index_of(np.asarray(cam_ids), obs.camera_ids)
        cols = _index_of(ds.point_ids, obs.point_ids)
        dense = np.zeros((C, N), dtype=bool)
        dense[rows, cols] = True
        if M != int(ds.visibility.sum()) or not np.array_equal(dense, ds.visibility):
            errors.append("observation list does not match the visibility mask")
        key = rows * N + cols
        if np.any(np.diff(key) <= 0):
            errors.append("observations are not strictly sorted by (camera, point) / contain duplicates")
        if np.any(obs.depth <= 0):
            errors.append("non-positive depth in observations")

    for cam in ds.cameras:
        orth, det = rotation_errors(cam.R_cw)
        if orth > atol:
            errors.append(f"camera {cam.camera_id}: R^T R deviates from I by {orth:.3e}")
        if det > atol:
            errors.append(f"camera {cam.camera_id}: det(R) deviates from +1 by {det:.3e}")
        if cam.K.shape != (3, 3) or cam.t_cw.shape != (3,):
            errors.append(f"camera {cam.camera_id}: bad K/t shapes")

    if errors:
        raise ValueError("Invalid dataset:\n  - " + "\n  - ".join(errors))
