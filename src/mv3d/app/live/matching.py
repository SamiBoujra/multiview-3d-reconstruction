"""Feature detection and matching on one rendered pair (Phase 3 / Phase 6 code paths).

The pair is the one of the Phase 6 matching figure: views 0 and ``j`` of the Phase 3 scene 3000
(ring of 16 cameras, 22.5 deg apart). Every method sees the identical images. Ground-truth
correctness of a match = residual to the exact transfer through the rendered surfaces <= 2 px
(:func:`mv3d.evaluation.correspondence.match_residuals`), verification = the Phase 3 essential-matrix
RANSAC (:func:`mv3d.matching.pairwise.verify_pair`).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .common import experiments_on_path, load_phase_config, torch_status

MATCHERS = ("sift", "orb", "sift_lightglue", "superpoint_lightglue")


def render_pair(view_j: int = 2, view_i: int = 0, seed: int | None = None):
    """Render scene ``seed`` (default: Phase 6 matching trial 0 = Phase 3 scene 3000)."""
    experiments_on_path()
    from phase3_images import render

    cfg = load_phase_config("phase6")
    seed = int(cfg["phase6"]["matching"]["trial_seed_base"]) if seed is None else int(seed)
    scene, cams = render(cfg, seed)
    return scene, cams, seed


def run_matcher(method: str, img_i: np.ndarray, img_j: np.ndarray, cam_i, cam_j, faces, ratio: float = 0.8,
                ransac_px: float = 2.0, correct_px: float = 2.0, seed: int = 0) -> dict[str, Any]:
    experiments_on_path()
    from phase6_matching import Method

    from mv3d.evaluation.correspondence import match_residuals
    from mv3d.matching.pairwise import verify_pair

    cfg = load_phase_config("phase6")
    p3 = cfg["phase3"]
    spec = cfg["phase6"]["matching"]["methods"][method]
    p3 = {**p3, "pipeline": {**p3["pipeline"], "matching": {**p3["pipeline"]["matching"], "ratio": float(ratio)}}}
    M = Method(spec, p3, int(cfg["phase6"]["matching"]["max_keypoints"]))
    fi, fj = M.extract(img_i), M.extract(img_j)
    if M.device == "cuda":  # time a second, warm call for the GPU (first call includes CUDA start-up)
        M.t_ext.clear()
        fi, fj = M.extract(img_i), M.extract(img_j)
    m = M.match(fi, fj)
    mo = p3["pipeline"]["matching"]
    t = time.perf_counter()
    vp = verify_pair(fi, fj, cam_i.intrinsics, cam_j.intrinsics, m, 0, 1, float(ransac_px),
                     np.random.default_rng(seed), mo["solver"], mo["min_inliers"], mo["confidence"],
                     mo["max_iterations"], mo["refine"])
    t_ver = time.perf_counter() - t
    ua, ub = fi.uv[m[:, 0]], fj.uv[m[:, 1]]
    r, vis = match_residuals(faces, cam_i, cam_j, ua, ub)
    correct = vis & (np.linalg.norm(np.nan_to_num(r, nan=np.inf), axis=1) <= correct_px)
    return {"method": method, "kp_i": fi.uv.astype(np.float32), "kp_j": fj.uv.astype(np.float32),
            "matches": m.astype(np.int32), "inliers": vp.inliers.astype(bool), "correct": correct.astype(bool),
            "transferable": vis.astype(bool), "R": vp.R, "t": vp.t,
            "extract_ms_per_image": 1e3 * float(np.mean(M.t_ext)), "match_ms": 1e3 * float(np.sum(M.t_match)),
            "verify_ms": 1e3 * t_ver, "device": M.device, "ratio": float(ratio), "ransac_px": float(ransac_px)}


def summarize(res: dict[str, Any]) -> dict[str, float]:
    inl, cor = res["inliers"], res["correct"]
    return {"keypoints_i": len(res["kp_i"]), "keypoints_j": len(res["kp_j"]), "putative": len(res["matches"]),
            "correct": int(cor.sum()), "precision": float(cor.mean()) if len(cor) else np.nan,
            "verified": int(inl.sum()), "verified_correct": int((inl & cor).sum()),
            "verified_precision": float((inl & cor).sum() / inl.sum()) if inl.any() else np.nan,
            "extract_ms_per_image": res["extract_ms_per_image"], "match_ms": res["match_ms"],
            "verify_ms": res["verify_ms"]}


def matching_job(params: dict[str, Any], progress=None) -> dict[str, Any]:
    """Worker entry point: render the pair, run the requested matchers."""
    if progress:
        progress(0.05, "rendering scene")
    scene, cams, seed = render_pair(int(params.get("view_j", 2)))
    i, j = 0, int(params.get("view_j", 2))
    out = {"images": (scene.views[i].image, scene.views[j].image), "seed": seed, "views": (i, j),
           "cams": [(c.intrinsics.K, c.R_cw, c.t_cw) for c in (cams[i], cams[j])], "results": {}, "skipped": {}}
    methods = params.get("methods", MATCHERS)
    for k, meth in enumerate(methods):
        if "lightglue" in meth:
            from .common import lightglue_status

            ok, why = lightglue_status()
            if not ok:
                out["skipped"][meth] = why
                continue
        if progress:
            progress(0.1 + 0.85 * k / len(methods), f"{meth}")
        out["results"][meth] = run_matcher(meth, scene.views[i].image, scene.views[j].image, cams[i], cams[j],
                                           scene.faces, params.get("ratio", 0.8), params.get("ransac_px", 2.0))
    out["device"] = torch_status()["device"]
    return out
