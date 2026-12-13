"""Serialisation of :class:`MultiViewDataset` (schema v1).

Directory layout::

    <dataset_dir>/
        metadata.json      schema version, seed, conventions, statistics, checksums
        cameras.json       intrinsics, R_cw, t_cw, C_w per camera
        points3d.npy       (N, 3) float64 world points, metres
        observations.npz   sparse observations + dense masks (see below)
        config.yaml        the fully resolved generation config
        images/            optional synthetic point visualisations (PNG)

``observations.npz`` keys:

    point3d_ids          (N,)   int64  id of row i of points3d.npy
    camera_ids           (M,)   int32  observing camera id
    point_ids            (M,)   int64  observed point id
    uv_gt                (M, 2) f64    noise-free projection
    uv                   (M, 2) f64    measured (noisy / outlier) position
    is_outlier           (M,)   bool
    depth                (M,)   f64    camera-space Z, metres
    geometric_visibility (C, N) bool   rows ordered as cameras.json
    visibility           (C, N) bool   after dropout; exactly the rows of the list

Floats in JSON are written with Python's shortest round-trip repr, so
camera parameters reload bit-exactly.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from mv3d.core.config import dump_config
from mv3d.datasets.schema import (
    CONVENTIONS,
    SCHEMA_VERSION,
    Camera,
    MultiViewDataset,
    Observations,
    validate_dataset,
)

_OBS_KEYS = ("camera_ids", "point_ids", "uv_gt", "uv", "is_outlier", "depth")


def array_checksums(ds: MultiViewDataset) -> dict[str, str]:
    """SHA-256 of every array's raw bytes (dtype and shape included)."""
    arrays: dict[str, np.ndarray] = {
        "points3d": ds.points3d,
        "point3d_ids": ds.point_ids,
        "geometric_visibility": ds.geometric_visibility,
        "visibility": ds.visibility,
        **{k: getattr(ds.observations, k) for k in _OBS_KEYS},
        "cameras": np.stack([np.concatenate([c.K.ravel(), c.R_cw.ravel(), c.t_cw]) for c in ds.cameras]),
    }
    out = {}
    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr)
        h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
        out[name] = h.hexdigest()
    return out


def save_dataset(ds: MultiViewDataset, out_dir: str | Path, config: Mapping[str, Any] | None = None,
                 overwrite: bool = False) -> Path:
    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite=True (CLI: --overwrite) to replace it")
        if not (out / "metadata.json").exists():
            raise FileExistsError(f"refusing to overwrite {out}: it does not look like a dataset directory")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    validate_dataset(ds)
    meta = dict(ds.metadata)
    meta["array_sha256"] = array_checksums(ds)
    meta["created_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    meta["files"] = ["metadata.json", "cameras.json", "points3d.npy", "observations.npz", "config.yaml"]

    _write_json(out / "cameras.json", {
        "schema_version": SCHEMA_VERSION,
        "conventions": CONVENTIONS,
        "cameras": [c.to_dict() for c in ds.cameras],
    })
    np.save(out / "points3d.npy", ds.points3d)
    np.savez(out / "observations.npz", point3d_ids=ds.point_ids,
             geometric_visibility=ds.geometric_visibility, visibility=ds.visibility,
             **{k: getattr(ds.observations, k) for k in _OBS_KEYS})
    if config is not None:
        dump_config(config, out / "config.yaml")
    _write_json(out / "metadata.json", meta)
    return out


def load_dataset(dataset_dir: str | Path, verify_checksums: bool = True) -> MultiViewDataset:
    d = Path(dataset_dir)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    if str(meta.get("schema_version", "")).split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(f"unsupported schema version {meta.get('schema_version')!r}")
    cams_json = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
    cameras = [Camera.from_dict(c) for c in cams_json["cameras"]]
    points = np.load(d / "points3d.npy", allow_pickle=False)
    with np.load(d / "observations.npz", allow_pickle=False) as z:
        obs = Observations(**{k: z[k] for k in _OBS_KEYS})
        ds = MultiViewDataset(cameras=cameras, point_ids=z["point3d_ids"], points3d=points,
                              observations=obs, geometric_visibility=z["geometric_visibility"],
                              visibility=z["visibility"], metadata=meta)
    validate_dataset(ds)
    if verify_checksums and "array_sha256" in meta:
        actual = array_checksums(ds)
        bad = [k for k, v in meta["array_sha256"].items() if actual.get(k) != v]
        if bad:
            raise ValueError(f"checksum mismatch for {bad} in {d}")
    return ds


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
