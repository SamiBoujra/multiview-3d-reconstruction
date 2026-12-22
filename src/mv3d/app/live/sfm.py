"""Images-to-SfM on a rendered Phase 4/5 scene (Phase 3 pipeline, Phase 2 incremental SfM + BA).

``scene_sfm`` renders scene ``seed`` exactly as the Phase 5/6 experiments do
(``experiments/phase5_patchmatch.prepare`` / ``sfm_setup``: same configuration, same RNG stream), runs
the SIFT pipeline, aligns the reconstruction to the ground truth with a Sim(3) fitted on the camera
centres, and returns everything the sparse-reconstruction views need. ``ba_mode`` overrides the
configured bundle-adjustment schedule (``geometric`` in Phase 3-6; ``none`` gives the no-BA comparison).
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from .common import experiments_on_path, load_phase_config


def render_scene(seed: int):
    experiments_on_path()
    from phase5_patchmatch import prepare

    cfg = load_phase_config("phase6")
    c, cams, scene = prepare(cfg, cfg["phase4"], int(seed))
    return cfg, cams, scene


def scene_sfm(seed: int, ba_mode: str | None = None, progress=None, scene_bundle=None) -> dict[str, Any]:
    from mv3d.core.rng import stream_rng
    from mv3d.evaluation.reconstruction import align_to_ground_truth
    from mv3d.geometry.rotations import rotation_error_deg
    from mv3d.geometry.triangulation import reprojection_error_matrix
    from mv3d.sfm.pipeline import run_image_sfm

    if progress:
        progress(0.02, f"rendering scene {seed}")
    cfg, cams, scene = scene_bundle if scene_bundle is not None else render_scene(seed)
    images = [v.image for v in scene.views]
    opts = copy.deepcopy(cfg["phase3"]["pipeline"])
    if ba_mode is not None:
        opts["sfm"]["ba"]["mode"] = ba_mode
    if progress:
        progress(0.1, f"SIFT + matching + incremental SfM ({len(images)} views, BA mode "
                      f"{opts['sfm']['ba']['mode']})")
    t = time.perf_counter()
    res = run_image_sfm(images, [c.intrinsics for c in cams], stream_rng(int(seed), "pipeline"), opts)
    t_sfm = time.perf_counter() - t
    rec = res.reconstruction
    gt_C = np.stack([c.center for c in cams])
    sim = align_to_ground_truth(rec.R_cw, rec.t_cw, rec.registered, gt_C)
    reg = rec.registered
    R_al = np.tile(np.eye(3), (len(cams), 1, 1))
    t_al = np.zeros((len(cams), 3))
    for v in np.flatnonzero(reg):
        R_al[v], t_al[v] = sim.apply_pose(rec.R_cw[v], rec.t_cw[v])
    C_al = np.stack([-R_al[v].T @ t_al[v] for v in range(len(cams))])
    rot_err = np.full(len(cams), np.nan)
    ctr_err = np.full(len(cams), np.nan)
    for v in np.flatnonzero(reg):
        rot_err[v] = float(rotation_error_deg(R_al[v], cams[v].R_cw))
        ctr_err[v] = float(np.linalg.norm(C_al[v] - gt_C[v]))
    valid = rec.valid_points
    err = reprojection_error_matrix(rec.cameras([c.intrinsics for c in cams]), res.tracks.uv, rec.obs, rec.points)
    obs_err = err[rec.obs & valid[:, None]]
    obs_err = obs_err[np.isfinite(obs_err)]
    pts = sim.apply(rec.points[valid])
    from mv3d.datasets.rendered import point_to_surface_distance

    surf = point_to_surface_distance(scene.faces, pts)
    return {"seed": int(seed), "ba_mode": opts["sfm"]["ba"]["mode"], "time_s": t_sfm, "timings_s": res.timings_s,
            "registered": reg.copy(), "registration_order": list(map(int, rec.registration_order)),
            "init_pair": tuple(map(int, rec.init_pair)) if rec.init_pair else None,
            "R_sfm": R_al, "t_sfm": t_al, "rot_err_deg": rot_err, "center_err_m": ctr_err,
            "points": pts, "point_surface_dist_m": surf, "track_length": rec.obs[valid].sum(1),
            "point_first_view": _first_view(rec.obs[valid], rec.registration_order),
            "obs_reproj_err_px": obs_err, "ba_log": [e for e in rec.log if e.get("step") == "ba"],
            "sim": {"s": float(sim.s), "R": sim.R.tolist(), "t": sim.t.tolist()},
            "num_tracks": int(res.tracks.mask.shape[0]), "keypoints_per_image": float(np.mean([len(f) for f in res.features])),
            "cams_gt": cams, "scene": scene}


def _first_view(obs: np.ndarray, order: list[int]) -> np.ndarray:
    """For each point, the registration step after which it is seen by >= 2 registered cameras."""
    rank = np.full(obs.shape[1], len(order) + 1)
    for k, v in enumerate(order):
        rank[v] = k
    r = np.sort(np.where(obs, rank[None, :], len(order) + 1), axis=1)
    return r[:, 1] if r.shape[1] > 1 else r[:, 0]


def sfm_metrics(r: dict[str, Any]) -> dict[str, float]:
    reg = r["registered"]
    return {"registered": int(reg.sum()), "views": int(reg.size), "points": int(len(r["points"])),
            "rotation_err_deg_median": float(np.nanmedian(r["rot_err_deg"])),
            "rotation_err_deg_max": float(np.nanmax(r["rot_err_deg"])),
            "center_err_mm_median": 1e3 * float(np.nanmedian(r["center_err_m"])),
            "reproj_rms_px": float(np.sqrt(np.mean(r["obs_reproj_err_px"] ** 2))),
            "point_surface_dist_mm_median": 1e3 * float(np.median(r["point_surface_dist_m"])),
            "track_length_mean": float(np.mean(r["track_length"])), "time_s": float(r["time_s"])}


def sfm_job(params: dict[str, Any], progress=None) -> dict[str, Any]:
    """Worker entry point: SfM on scene ``params['seed']``; arrays in the demo-bundle scene format."""
    from .scene import mesh_quads

    seed = int(params["seed"])
    sb = render_scene(seed)
    cfg, cams, scene = sb
    r = scene_sfm(seed, params.get("ba_mode"), progress, sb)
    arr = {"K": cams[0].intrinsics.K, "R_gt": np.stack([c.R_cw for c in cams]),
           "t_gt": np.stack([c.t_cw for c in cams]), "mesh": mesh_quads(scene.faces),
           "R_sfm": r["R_sfm"], "t_sfm": r["t_sfm"], "registered": r["registered"],
           "points": r["points"].astype(np.float32), "point_dist": r["point_surface_dist_m"].astype(np.float32),
           "track_length": r["track_length"], "point_first_step": r["point_first_view"],
           "obs_reproj_err": r["obs_reproj_err_px"].astype(np.float32), "rot_err_deg": r["rot_err_deg"],
           "center_err_m": r["center_err_m"]}
    meta = {"seed": seed, "views": len(cams),
            "sfm": {"ba_mode": r["ba_mode"], "metrics": sfm_metrics(r), "registration_order": r["registration_order"],
                    "init_pair": r["init_pair"], "ba_log": r["ba_log"]}}
    return {"meta": meta, "arr": arr}
