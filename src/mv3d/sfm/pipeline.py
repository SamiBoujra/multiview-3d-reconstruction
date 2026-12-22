"""Images -> features -> verified matches -> tracks -> incremental SfM.

All image pairs are matched (exhaustive; fine for tens of images). Options:

* ``features``: ``method`` (sift | orb), ``max_features``, ``correct_offset`` (SIFT
  +0.25 px, see :mod:`mv3d.features.detection`), ``contrast_threshold`` (SIFT);
* ``matching``: ``ratio``, ``mutual``, ``solver`` (ours_8pt | cv2_5pt_magsac),
  ``threshold_px`` (Sampson), ``min_inliers``, ``confidence``, ``max_iterations``,
  ``refine`` (Sampson LM of each pair before classifying inliers);
* ``tracks``: ``min_length``;
* ``sfm``: options of :func:`mv3d.sfm.incremental.run_incremental_sfm`.

Optional hooks (Phase 6; default ``None`` = the classical path above, unchanged):
``extractor(image) -> Features`` replaces :func:`detect`, and
``matcher(f_i, f_j) -> (M, 2)`` index pairs replaces :func:`match_descriptors`
(e.g. learned features and LightGlue, :mod:`mv3d.neural.features`). Geometric
verification, tracks and incremental SfM are always this package's.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mv3d.camera.pinhole import Intrinsics
from mv3d.features.detection import Features, detect
from mv3d.matching.pairwise import Tracks, VerifiedPair, build_tracks, match_descriptors, verify_pair
from mv3d.sfm.incremental import Reconstruction, run_incremental_sfm

DEFAULT_PIPELINE: dict[str, Any] = {
    "features": {"method": "sift", "max_features": 4000, "correct_offset": True, "contrast_threshold": 0.02},
    "matching": {"ratio": 0.8, "mutual": True, "solver": "cv2_5pt_magsac", "threshold_px": 2.0, "min_inliers": 15,
                 "confidence": 0.999, "max_iterations": 10000, "refine": False},
    "tracks": {"min_length": 2},
    "sfm": {},
}


def merge_pipeline_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_PIPELINE)
    for k, v in (options or {}).items():
        if k not in out:
            raise KeyError(f"unknown pipeline option group {k!r}")
        if k == "sfm":
            out["sfm"] = copy.deepcopy(dict(v))
            continue
        for kk, vv in v.items():
            if kk not in out[k]:
                raise KeyError(f"unknown pipeline option {k}.{kk}")
            out[k][kk] = vv
    return out


@dataclass
class ImageSfMResult:
    features: list[Features]
    putative: dict[tuple[int, int], np.ndarray]
    pairs: list[VerifiedPair]
    tracks: Tracks
    reconstruction: Reconstruction
    timings_s: dict[str, float] = field(default_factory=dict)


def run_image_sfm(images: Sequence[np.ndarray], intrinsics: Sequence[Intrinsics], rng: np.random.Generator,
                  options: Mapping[str, Any] | None = None,
                  extractor: Callable[[np.ndarray], Features] | None = None,
                  matcher: Callable[[Features, Features], np.ndarray] | None = None) -> ImageSfMResult:
    opt = merge_pipeline_options(options)
    tm: dict[str, float] = {}
    t0 = time.perf_counter()
    fo = opt["features"]
    if extractor is None:
        feats = [detect(im, fo["method"], fo["max_features"], fo["correct_offset"], fo["contrast_threshold"])
                 for im in images]
    else:
        feats = [extractor(im) for im in images]
    tm["features"] = time.perf_counter() - t0
    V = len(images)
    putative: dict[tuple[int, int], np.ndarray] = {}
    pairs: list[VerifiedPair] = []
    t_match = t_ver = 0.0
    mo = opt["matching"]
    for i in range(V):
        for j in range(i + 1, V):
            t1 = time.perf_counter()
            if matcher is None:
                m = match_descriptors(feats[i], feats[j], mo["ratio"], mo["mutual"])
            else:
                m = np.asarray(matcher(feats[i], feats[j]), np.int64).reshape(-1, 2)
            t_match += time.perf_counter() - t1
            putative[(i, j)] = m
            vp = verify_pair(feats[i], feats[j], intrinsics[i], intrinsics[j], m, i, j, mo["threshold_px"], rng,
                             mo["solver"], mo["min_inliers"], mo["confidence"], mo["max_iterations"],
                             mo["refine"])
            t_ver += vp.time_s
            pairs.append(vp)
    tm["matching"], tm["verification"] = t_match, t_ver
    t1 = time.perf_counter()
    tracks = build_tracks(feats, pairs, opt["tracks"]["min_length"])
    tm["tracks"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    rec = run_incremental_sfm(intrinsics, tracks.uv, tracks.mask, rng, opt["sfm"])
    tm["sfm"] = time.perf_counter() - t1
    tm["total"] = time.perf_counter() - t0
    return ImageSfMResult(feats, putative, pairs, tracks, rec, tm)
