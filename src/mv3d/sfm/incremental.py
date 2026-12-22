"""Incremental structure from motion with known intrinsics and known data association.

Input: per-camera intrinsics and dense tracks ``uv (N, V, 2)``, ``mask (N, V)``, i.e.
which 2D observations belong to the same 3D point (from the synthetic generator; a
feature matcher is a later phase). Observations may be noisy or gross outliers;
camera poses are *not* used.

Pipeline (each step logged in ``Reconstruction.log``):

1. **Initial pair.** Candidate pairs are ranked by the number of common tracks. For
   each (at most ``init.max_pairs``) the relative pose is estimated robustly (8-point
   RANSAC + Sampson LM, Phase 1). The first pair whose robustly triangulated inliers
   number at least ``init.min_points`` with median triangulation angle at least
   ``init.min_median_angle_deg`` is accepted. Gauge: the first camera is the world
   frame, ``|t|`` of the second is 1 (unit baseline).
2. **Registration loop.** The unregistered camera that sees the most reconstructed
   points is registered by RANSAC PnP (``registration.solver``: this project's 6-point
   DLT RANSAC, or OpenCV's P3P RANSAC as hypothesis generator; LM refinement either way) if it has ``>= registration.min_inliers``
   inliers; otherwise the next candidate is tried; the loop ends when none succeeds.
3. After each registration: the new camera's PnP inliers are added to existing
   tracks; tracks with >= 2 registered observations that are not yet reconstructed
   are triangulated robustly (:func:`triangulate_robust`) and reconstructed tracks
   with unused registered observations are re-triangulated (kept if they gain
   inliers); then, depending on
   ``ba.mode``, a global bundle adjustment with a robust loss is run, observations
   with reprojection error above ``filter.max_reproj_px`` are removed and points left
   with < 2 observations or a ray angle below ``triangulation.min_angle_deg`` are dropped.
4. **Final** global bundle adjustment + filtering (repeated while filtering changes
   anything, at most ``ba.final_rounds`` times). Only here are points with fewer than
   ``triangulation.min_views`` observations removed.

``ba.mode``: ``every`` (global BA after every registration), ``geometric`` (global BA
after a registration only once the number of registered cameras has grown by the
factor ``ba.growth_ratio`` since the last BA, the schedule used by COLMAP's global
BA; O(log V) BAs instead of O(V)), ``final`` (only step 4), ``none`` (no BA at all;
points are still triangulated with DLT + LM).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.geometry.epipolar import estimate_relative_pose
from mv3d.geometry.pnp import solve_pnp_ransac, solve_pnp_ransac_cv2
from mv3d.geometry.triangulation import (
    reprojection_error_matrix, triangulate_robust, triangulation_angle_deg,
)
from mv3d.optimization.bundle_adjustment import bundle_adjust

DEFAULT_OPTIONS: dict[str, Any] = {
    "init": {"min_common": 30, "max_pairs": 10, "min_points": 30, "min_median_angle_deg": 3.0},
    "ransac": {"essential_threshold_px": 2.0, "pnp_threshold_px": 2.0, "confidence": 0.999,
               "max_iterations": 10000},
    "triangulation": {"threshold_px": 2.0, "min_angle_deg": 2.0, "min_views": 2},
    "registration": {"min_inliers": 20, "solver": "ours"},
    "ba": {"mode": "every", "loss": "cauchy", "loss_scale_px": 1.0, "max_iter": 50, "ftol": 1e-6,
           "final_rounds": 3, "growth_ratio": 1.25},
    "filter": {"max_reproj_px": 2.0},
}


def merge_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_OPTIONS)
    for k, v in (options or {}).items():
        if k not in out:
            raise KeyError(f"unknown SfM option group {k!r}")
        for kk, vv in v.items():
            if kk not in out[k]:
                raise KeyError(f"unknown SfM option {k}.{kk}")
            out[k][kk] = vv
    if out["ba"]["mode"] not in ("every", "geometric", "final", "none"):
        raise ValueError("ba.mode must be every | geometric | final | none")
    if out["registration"]["solver"] not in ("ours", "cv2_p3p"):
        raise ValueError("registration.solver must be ours | cv2_p3p")
    if out["ba"]["growth_ratio"] <= 1.0:
        raise ValueError("ba.growth_ratio must be > 1")
    return out


@dataclass
class Reconstruction:
    R_cw: np.ndarray  # (V, 3, 3); identity for unregistered cameras
    t_cw: np.ndarray  # (V, 3); zero for unregistered
    registered: np.ndarray  # (V,) bool
    points: np.ndarray  # (N, 3); NaN where not reconstructed
    obs: np.ndarray  # (N, V) bool, observations used by the reconstruction
    registration_order: list[int]
    init_pair: tuple[int, int] | None
    timings_s: dict[str, float] = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    ba_runs: int = 0

    @property
    def valid_points(self) -> np.ndarray:
        return np.all(np.isfinite(self.points), axis=1)

    def cameras(self, intrinsics: Sequence[Intrinsics]) -> list[PinholeCamera]:
        return [PinholeCamera(k, self.R_cw[v], self.t_cw[v], camera_id=v) for v, k in enumerate(intrinsics)]


class _Timer:
    def __init__(self, store: dict[str, float], key: str):
        self.store, self.key = store, key

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        self.store[self.key] = self.store.get(self.key, 0.0) + time.perf_counter() - self.t0


def run_incremental_sfm(intrinsics: Sequence[Intrinsics], uv: np.ndarray, mask: np.ndarray,
                        rng: np.random.Generator, options: Mapping[str, Any] | None = None) -> Reconstruction:
    """Reconstruct cameras and points from tracks (see module docstring)."""
    opt = merge_options(options)
    t_start = time.perf_counter()
    N, V = mask.shape
    rec = Reconstruction(np.tile(np.eye(3), (V, 1, 1)), np.zeros((V, 3)), np.zeros(V, bool),
                         np.full((N, 3), np.nan), np.zeros((N, V), bool), [], None)
    tm = rec.timings_s

    def cams() -> list[PinholeCamera]:
        return rec.cameras(intrinsics)

    # ------------------------------------------------------------------ 1. initial pair
    with _Timer(tm, "init_pair"):
        common = mask.T.astype(np.int64) @ mask.astype(np.int64)
        pairs = [(int(common[a, b]), a, b) for a in range(V) for b in range(a + 1, V)
                 if common[a, b] >= opt["init"]["min_common"]]
        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        for n_common, a, b in pairs[: opt["init"]["max_pairs"]]:
            idx = np.flatnonzero(mask[:, a] & mask[:, b])
            ka, kb = intrinsics[a], intrinsics[b]
            xa = ka.pixel_to_normalized(uv[idx, a])
            xb = kb.pixel_to_normalized(uv[idx, b])
            f = 0.5 * (ka.fx + ka.fy + kb.fx + kb.fy) / 2.0
            est = estimate_relative_pose(xa, xb, robust=True, threshold=opt["ransac"]["essential_threshold_px"] / f,
                                         rng=rng, confidence=opt["ransac"]["confidence"],
                                         max_iterations=opt["ransac"]["max_iterations"])
            entry = {"step": "init_candidate", "pair": [a, b], "common": n_common,
                     "essential_inliers": int(est["inliers"].sum()), "iterations": int(est["num_iterations"])}
            if est["R"] is None:
                rec.log.append(entry | {"accepted": False, "reason": "no model"})
                continue
            R_t = [np.eye(3), est["R"]]
            t_t = [np.zeros(3), est["t"] / np.linalg.norm(est["t"])]
            pair_cams = [PinholeCamera(intrinsics[a], R_t[0], t_t[0]), PinholeCamera(intrinsics[b], R_t[1], t_t[1])]
            sel = idx[est["inliers"]]
            tri = triangulate_robust(pair_cams, uv[sel][:, [a, b]], np.ones((sel.size, 2), bool),
                                     opt["triangulation"]["threshold_px"], opt["triangulation"]["min_angle_deg"])
            n_ok = int(tri.valid.sum())
            med = float(np.median(tri.angle_deg[tri.valid])) if n_ok else 0.0
            ok = n_ok >= opt["init"]["min_points"] and med >= opt["init"]["min_median_angle_deg"]
            rec.log.append(entry | {"triangulated": n_ok, "median_angle_deg": med, "accepted": ok})
            if not ok:
                continue
            rec.R_cw[a], rec.t_cw[a] = R_t[0], t_t[0]
            rec.R_cw[b], rec.t_cw[b] = R_t[1], t_t[1]
            rec.registered[[a, b]] = True
            rec.registration_order += [a, b]
            rec.init_pair = (a, b)
            good = sel[tri.valid]
            rec.points[good] = tri.X[tri.valid]
            rec.obs[good, a] = tri.inliers[tri.valid, 0]
            rec.obs[good, b] = tri.inliers[tri.valid, 1]
            break
    if rec.init_pair is None:
        tm["total"] = time.perf_counter() - t_start
        return rec
    gauge = {"fixed_cameras": [rec.init_pair[0]], "scale_camera": rec.init_pair[1]}

    # ------------------------------------------------------------------ helpers
    def run_ba(tag: str):
        if opt["ba"]["mode"] == "none":
            return
        with _Timer(tm, "bundle_adjustment"):
            regs = np.flatnonzero(rec.registered)
            pts = np.flatnonzero(rec.valid_points & (rec.obs.sum(1) >= 1))
            sub = rec.obs[np.ix_(pts, regs)]
            p, c = np.nonzero(sub)
            cam_list = [cams()[v] for v in regs]
            col = {int(v): i for i, v in enumerate(regs)}
            res = bundle_adjust(cam_list, rec.points[pts], c, p, uv[pts[p], regs[c]],
                                fixed_cameras=[col[gauge["fixed_cameras"][0]]],
                                scale_camera=col[gauge["scale_camera"]],
                                loss=opt["ba"]["loss"], loss_scale_px=opt["ba"]["loss_scale_px"],
                                max_iter=opt["ba"]["max_iter"], ftol=opt["ba"]["ftol"])
            for i, v in enumerate(regs):
                rec.R_cw[v], rec.t_cw[v] = res.cameras[i].R_cw, res.cameras[i].t_cw
            rec.points[pts] = res.points
            rec.ba_runs += 1
            rec.log.append({"step": "ba", "tag": tag, "cameras": int(regs.size), "points": int(pts.size),
                            "observations": int(p.size), "rms_before_px": res.initial_rms_px,
                            "rms_after_px": res.final_rms_px, "iterations": res.iterations,
                            "stop": res.stop_reason, "time_s": res.time_s})

    def filter_observations(tag: str, final: bool = False) -> int:
        with _Timer(tm, "filtering"):
            regs = rec.registered
            err = reprojection_error_matrix(cams(), uv, rec.obs, rec.points)
            bad = rec.obs & ~(err <= opt["filter"]["max_reproj_px"])
            rec.obs &= ~bad
            centers = np.stack([c.center for c in cams()])
            n = rec.obs.sum(1)
            # min_views > 2 is enforced only on the final reconstruction: during the
            # incremental phase a point may be seen by only 2 registered cameras so far.
            mv = max(2, opt["triangulation"]["min_views"]) if final else 2
            drop = rec.valid_points & (n < mv)
            keep = rec.valid_points & (n >= mv)
            if keep.any():
                ang = triangulation_angle_deg(centers[regs], rec.points[keep], rec.obs[keep][:, regs])
                low = np.zeros(N, bool)
                low[np.flatnonzero(keep)[ang < opt["triangulation"]["min_angle_deg"]]] = True
                drop |= low
            rec.points[drop] = np.nan
            rec.obs[drop] = False
            rec.log.append({"step": "filter", "tag": tag, "removed_observations": int(bad.sum()),
                            "removed_points": int(drop.sum())})
            return int(bad.sum() + drop.sum())

    def triangulate_new(tag: str):
        """Triangulate new tracks and *re-triangulate* reconstructed ones.

        A reconstructed point is re-triangulated when it has registered observations
        that it does not use; the new solution replaces it only if it has strictly more
        inlier observations. Without this, a point triangulated early from two views,
        one of them an outlier that happens to lie near the epipolar line, would keep
        its wrong position for the rest of the reconstruction.
        """
        with _Timer(tm, "triangulation"):
            regs = np.flatnonzero(rec.registered)
            n_reg = mask[:, regs].sum(1)
            n_used = rec.obs[:, regs].sum(1)
            valid = rec.valid_points
            todo = np.flatnonzero((n_reg >= 2) & (~valid | (n_reg > n_used)))
            if todo.size == 0:
                return
            cl = [cams()[v] for v in regs]
            tri = triangulate_robust(cl, uv[todo][:, regs], mask[todo][:, regs],
                                     opt["triangulation"]["threshold_px"], opt["triangulation"]["min_angle_deg"])
            n_new = tri.inliers.sum(1)
            adopt = tri.valid & (~valid[todo] | (n_new > n_used[todo]))
            ok = todo[adopt]
            was_valid = valid[ok]
            rec.points[ok] = tri.X[adopt]
            rec.obs[ok] = False
            rec.obs[np.ix_(ok, regs)] = tri.inliers[adopt]
            rec.log.append({"step": "triangulate", "tag": tag, "candidates": int(todo.size),
                            "new_points": int((~was_valid).sum()), "retriangulated": int(was_valid.sum())})

    last_ba_count = [0]
    if opt["ba"]["mode"] in ("every", "geometric"):
        run_ba("init")
        filter_observations("init")
        last_ba_count[0] = int(rec.registered.sum())

    # ------------------------------------------------------------------ 2-3. registration loop
    while not rec.registered.all():
        valid = rec.valid_points
        counts = [(int((mask[:, v] & valid).sum()), v) for v in range(V) if not rec.registered[v]]
        counts.sort(key=lambda x: (-x[0], x[1]))
        done = False
        for n_vis, v in counts:
            if n_vis < opt["registration"]["min_inliers"]:
                break
            with _Timer(tm, "registration"):
                idx = np.flatnonzero(mask[:, v] & valid)
                cam0 = PinholeCamera(intrinsics[v], np.eye(3), np.zeros(3))
                pnp = solve_pnp_ransac if opt["registration"]["solver"] == "ours" else solve_pnp_ransac_cv2
                rr = pnp(cam0, rec.points[idx], uv[idx, v], opt["ransac"]["pnp_threshold_px"], rng,
                                      confidence=opt["ransac"]["confidence"],
                                      max_iterations=opt["ransac"]["max_iterations"])
            entry = {"step": "register_candidate", "camera": int(v), "visible_points": n_vis,
                     "pnp_inliers": int(rr.num_inliers), "iterations": int(rr.num_iterations)}
            if rr.model is None or rr.num_inliers < opt["registration"]["min_inliers"]:
                rec.log.append(entry | {"accepted": False})
                continue
            rec.log.append(entry | {"accepted": True})
            rec.R_cw[v], rec.t_cw[v] = rr.model
            rec.registered[v] = True
            rec.registration_order.append(int(v))
            rec.obs[idx[rr.inliers], v] = True
            triangulate_new(f"after_{v}")
            n_reg = int(rec.registered.sum())
            if opt["ba"]["mode"] == "every" or (
                    opt["ba"]["mode"] == "geometric" and n_reg >= opt["ba"]["growth_ratio"] * last_ba_count[0]):
                run_ba(f"after_{v}")
                filter_observations(f"after_{v}")
                last_ba_count[0] = n_reg
            done = True
            break
        if not done:
            break

    # ------------------------------------------------------------------ 4. final BA
    if opt["ba"]["mode"] != "none":
        for k in range(opt["ba"]["final_rounds"]):
            run_ba(f"final_{k}")
            if filter_observations(f"final_{k}", final=True) == 0:
                break
    else:
        filter_observations("final", final=True)
    tm["total"] = time.perf_counter() - t_start
    return rec
