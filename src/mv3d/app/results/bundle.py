"""The demo bundle: a compact, provenance-stamped extract of saved Phase 1-6 (and 6.5) results.

The bundle is produced by ``scripts/build_demo_bundle.py`` from ``outputs/`` and ``data/`` (both
git-ignored, several GB) and is all that demo mode needs: no GPU, no checkpoints, no dataset.
Nothing in it is computed for display only, except where the manifest says so (display subsamples of
point clouds, per-point grey values taken from the rendered images, SfM states recomputed with the
recorded seeds). The manifest records, for every item, the source file(s) and their SHA-256.

Layout (``<root>/``)::

    manifest.json                 version, git commit, sources {name: {path, sha256, bytes}}, notes
    summaries/<name>.json         verbatim copies of experiment summary.json files
    records/<name>.csv            verbatim (or row-filtered, see manifest) copies of results.csv files
    stereo/pairs.json, pairs.npz  benchmark pairs (images, ground truth, per-pair metrics)
    stereo/predictions.npz        saved disparity maps of every method (float16, from examples.npz)
    scenes/scene_<seed>.json/.npz cameras (true + SfM), sparse points, mesh, images, BA log
    clouds/index.json, *.npz      fused dense clouds (display subsample) with distances and grey values
    matching/pair.json, pair.npz  one image pair, keypoints and matches of every matcher
    training/<run>.json           history.json of each training run; training/mlflow.json (params, tags)
"""

from __future__ import annotations

import csv
import json
import os
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[4]


class BundleError(RuntimeError):
    """The bundle is missing, has the wrong version, or lacks an item."""


def locate_bundle(explicit: str | os.PathLike | None = None) -> Path | None:
    """``explicit`` > ``$MV3D_DEMO_BUNDLE`` > ``<repo>/demo/bundle``; None when nothing is found."""
    cands = [explicit, os.environ.get("MV3D_DEMO_BUNDLE"), REPO_ROOT / "demo" / "bundle"]
    for c in cands:
        if c and (Path(c) / "manifest.json").exists():
            return Path(c)
    return None


class DemoBundle:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        mf = self.root / "manifest.json"
        if not mf.exists():
            raise BundleError(f"no demo bundle at {self.root} (run scripts/build_demo_bundle.py)")
        self.manifest: dict[str, Any] = json.loads(mf.read_text(encoding="utf-8"))
        if self.manifest.get("bundle_version") != BUNDLE_VERSION:
            raise BundleError(f"bundle version {self.manifest.get('bundle_version')} != {BUNDLE_VERSION}")
        self._json: dict[str, Any] = {}
        self._npz: dict[str, Any] = {}

    # ------------------------------------------------------------------ generic access
    def has(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def json(self, rel: str) -> Any:
        if rel not in self._json:
            p = self.root / rel
            if not p.exists():
                raise BundleError(f"bundle item missing: {rel}")
            self._json[rel] = json.loads(p.read_text(encoding="utf-8"))
        return self._json[rel]

    def npz(self, rel: str):
        if rel not in self._npz:
            p = self.root / rel
            if not p.exists():
                raise BundleError(f"bundle item missing: {rel}")
            self._npz[rel] = np.load(p, allow_pickle=False)
        return self._npz[rel]

    def records(self, name: str) -> list[dict[str, str]]:
        p = self.root / "records" / f"{name}.csv"
        if not p.exists():
            raise BundleError(f"bundle item missing: records/{name}.csv")
        with open(p, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def summary(self, name: str) -> Any:
        return self.json(f"summaries/{name}.json")

    def source(self, name: str) -> dict[str, Any]:
        """Provenance of a bundle item: ``{"path", "sha256", "bytes"}`` of the original file."""
        return self.manifest.get("sources", {}).get(name, {})

    def provenance(self, name: str) -> str:
        s = self.source(name)
        if not s:
            return f"bundle item '{name}' (no source recorded)"
        return f"{s['path']} (sha256 {s['sha256'][:12]}…)"

    @property
    def git_commit(self) -> str:
        return self.manifest.get("git_commit", "unknown")

    @property
    def hardware(self) -> dict[str, Any]:
        return self.manifest.get("hardware", {})

    # ------------------------------------------------------------------ typed helpers
    @cached_property
    def stereo_pairs(self) -> list[dict[str, Any]]:
        return self.json("stereo/pairs.json")

    def stereo_pair(self, pair_id: str) -> dict[str, np.ndarray]:
        z = self.npz("stereo/pairs.npz")
        return {k.split("::", 1)[1]: z[k] for k in z.files if k.startswith(pair_id + "::")}

    def stereo_prediction(self, method: str, pair_id: str) -> np.ndarray | None:
        z = self.npz("stereo/predictions.npz")
        k = f"{method}::{pair_id}"
        return z[k].astype(np.float32) if k in z.files else None

    def stereo_methods_for(self, pair_id: str) -> list[str]:
        z = self.npz("stereo/predictions.npz")
        return [k.split("::", 1)[0] for k in z.files if k.endswith("::" + pair_id)]

    @cached_property
    def clouds_index(self) -> list[dict[str, Any]]:
        return self.json("clouds/index.json") if self.has("clouds/index.json") else []

    def cloud(self, key: str) -> dict[str, np.ndarray]:
        """``points`` (N, 3) float32, ``dist`` (N,) float32 [m], ``grey`` (N,); lite bundles store
        uint16 coordinates on the bounding box (``points_q``, ``origin``, ``scale``) and float16 distances."""
        z = self.npz(f"clouds/{key}.npz")
        out = {k: z[k] for k in z.files}
        if "points_q" in out:
            out["points"] = (out.pop("origin") + out.pop("points_q") * out.pop("scale")).astype(np.float32)
        out["dist"] = out["dist"].astype(np.float32)
        return out

    def scene_seeds(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in (self.root / "scenes").glob("scene_*.json"))

    def scene(self, seed: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        meta = self.json(f"scenes/scene_{seed}.json")
        z = self.npz(f"scenes/scene_{seed}.npz")
        return meta, {k: z[k] for k in z.files}

    def training_runs(self) -> dict[str, dict[str, Any]]:
        out = {}
        for p in sorted((self.root / "training").glob("*.json")):
            if p.stem != "mlflow":
                out[p.stem] = self.json(f"training/{p.name}")
        return out

    def mlflow(self) -> dict[str, Any]:
        return self.json("training/mlflow.json") if self.has("training/mlflow.json") else {}
