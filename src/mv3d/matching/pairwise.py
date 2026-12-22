"""Descriptor matching, geometric verification and track building.

* :func:`match_descriptors` - brute-force k = 2 nearest neighbours, Lowe's ratio test,
  optional mutual (cross) check.
* :func:`verify_pair` - robust essential-matrix estimation on the putative matches
  (intrinsics known): either this project's 8-point RANSAC + Sampson LM (Phase 1) or
  OpenCV's 5-point solver inside USAC-MAGSAC as the hypothesis generator, followed by
  the same LM refinement and inlier classification, so only the hypothesis stage
  differs between the two.
* :func:`build_tracks` - union-find over (image, keypoint) nodes of the verified
  matches; components with two different keypoints in one image are *inconsistent*
  and dropped (no attempt to split them).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from mv3d.camera.pinhole import Intrinsics
from mv3d.features.detection import Features
from mv3d.geometry.epipolar import estimate_relative_pose, refine_relative_pose, sampson_distance
from mv3d.geometry.rotations import hat

SOLVERS = ("ours_8pt", "cv2_5pt_magsac")


def match_descriptors(f1: Features, f2: Features, ratio: float = 0.8, mutual: bool = True) -> np.ndarray:
    """Putative matches ``(M, 2)`` of indices into ``f1``, ``f2``."""
    if len(f1) < 2 or len(f2) < 2:
        return np.zeros((0, 2), np.int64)
    bf = cv2.BFMatcher(f1.norm, crossCheck=False)
    knn = bf.knnMatch(f1.descriptors, f2.descriptors, k=2)
    q, t, d1, d2 = [], [], [], []
    for m in knn:
        if len(m) == 2:
            q.append(m[0].queryIdx)
            t.append(m[0].trainIdx)
            d1.append(m[0].distance)
            d2.append(m[1].distance)
    q, t, d1, d2 = (np.asarray(x) for x in (q, t, d1, d2))
    keep = d1 < ratio * d2
    pairs = np.column_stack([q[keep], t[keep]]).astype(np.int64)
    if mutual and pairs.size:
        back = bf.match(f2.descriptors, f1.descriptors)  # best match of every f2 keypoint
        best_of_2 = np.full(len(f2), -1)
        for m in back:
            best_of_2[m.queryIdx] = m.trainIdx
        pairs = pairs[best_of_2[pairs[:, 1]] == pairs[:, 0]]
    return pairs


@dataclass
class VerifiedPair:
    i: int
    j: int
    matches: np.ndarray  # (M, 2) putative
    inliers: np.ndarray  # (M,) bool
    R: np.ndarray | None
    t: np.ndarray | None
    time_s: float = 0.0
    stats: dict = field(default_factory=dict)


def verify_pair(f1: Features, f2: Features, K1: Intrinsics, K2: Intrinsics, matches: np.ndarray, i: int, j: int,
                threshold_px: float, rng: np.random.Generator, solver: str = "ours_8pt",
                min_inliers: int = 15, confidence: float = 0.999, max_iterations: int = 10000,
                refine: bool = False) -> VerifiedPair:
    """Essential-matrix verification. ``threshold_px`` is a Sampson distance in pixels.

    With ``refine`` the pose is refined by Sampson LM before the final inlier
    classification; without it (default; verification only needs the inlier set) the
    inliers are classified with the RANSAC model.
    """
    t0 = time.perf_counter()
    m = matches.shape[0]
    empty = VerifiedPair(i, j, matches, np.zeros(m, bool), None, None)
    if m < max(8, min_inliers):
        empty.time_s = time.perf_counter() - t0
        return empty
    x1 = K1.pixel_to_normalized(f1.uv[matches[:, 0]])
    x2 = K2.pixel_to_normalized(f2.uv[matches[:, 1]])
    f = 0.25 * (K1.fx + K1.fy + K2.fx + K2.fy)
    thr = threshold_px / f
    if solver == "ours_8pt":
        est = estimate_relative_pose(x1, x2, robust=True, threshold=thr, rng=rng, confidence=confidence,
                                     max_iterations=max_iterations, refine=refine)
        R, t, inl = est["R"], est["t"], est["inliers"]
    elif solver == "cv2_5pt_magsac":
        cv2.setRNGSeed(int(rng.integers(2**31 - 1)))
        E, mask = cv2.findEssentialMat(x1, x2, np.eye(3), method=cv2.USAC_MAGSAC, prob=confidence,
                                       threshold=thr, maxIters=max_iterations)
        if E is None or E.shape != (3, 3):
            empty.time_s = time.perf_counter() - t0
            return empty
        sel = mask.ravel().astype(bool)
        _, Rc, tc, _ = cv2.recoverPose(E, x1[sel], x2[sel], np.eye(3))
        R, t = Rc, tc.ravel()
        if refine:
            R, t = refine_relative_pose(R, t, x1[sel], x2[sel])[:2]
        inl = sampson_distance(hat(t) @ R, x1, x2) <= thr
    else:
        raise ValueError(f"unknown solver {solver!r}; expected one of {SOLVERS}")
    if R is None or inl.sum() < min_inliers:
        empty.time_s = time.perf_counter() - t0
        return empty
    return VerifiedPair(i, j, matches, inl, R, t, time.perf_counter() - t0)


class _UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        root = a
        while self.p[root] != root:
            root = self.p[root]
        while self.p[a] != root:
            self.p[a], a = root, self.p[a]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


@dataclass
class Tracks:
    uv: np.ndarray  # (T, V, 2) NaN where absent
    mask: np.ndarray  # (T, V) bool
    keypoint: np.ndarray  # (T, V) int, -1 where absent
    num_inconsistent: int  # components dropped (two keypoints in one image)


def build_tracks(features: Sequence[Features], pairs: Sequence[VerifiedPair], min_length: int = 2) -> Tracks:
    """Connected components of the verified-match graph -> tracks."""
    V = len(features)
    offs = np.concatenate([[0], np.cumsum([len(f) for f in features])])
    uf = _UnionFind(int(offs[-1]))
    used = np.zeros(int(offs[-1]), bool)
    for p in pairs:
        if p.R is None:
            continue
        for a, b in p.matches[p.inliers]:
            na, nb = offs[p.i] + a, offs[p.j] + b
            uf.union(na, nb)
            used[na] = used[nb] = True
    nodes = np.flatnonzero(used)
    roots = np.array([uf.find(n) for n in nodes], dtype=np.int64)
    img = np.searchsorted(offs, nodes, side="right") - 1
    kp = nodes - offs[img]
    order = np.argsort(roots, kind="stable")
    roots, img, kp = roots[order], img[order], kp[order]
    starts = np.flatnonzero(np.r_[True, roots[1:] != roots[:-1]])
    ends = np.r_[starts[1:], roots.size]
    uv_l, kp_l, bad = [], [], 0
    for s, e in zip(starts, ends):
        ii = img[s:e]
        if np.unique(ii).size != ii.size:
            bad += 1
            continue
        if ii.size < min_length:
            continue
        row = np.full(V, -1)
        row[ii] = kp[s:e]
        kp_l.append(row)
    T = len(kp_l)
    kpm = np.array(kp_l, np.int64).reshape(T, V)
    mask = kpm >= 0
    uv = np.full((T, V, 2), np.nan)
    for v in range(V):
        m = mask[:, v]
        uv[m, v] = features[v].uv[kpm[m, v]]
    return Tracks(uv, mask, kpm, bad)
