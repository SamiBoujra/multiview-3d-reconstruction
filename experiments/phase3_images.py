"""Phase 3 experiments: from rendered images to a reconstruction, against exact ground truth.

Studies (configuration: ``configs/phase3.yaml``):

1. matching   - SIFT (with / without the +0.25 px offset correction) and ORB on
                image pairs grouped by viewpoint change: putative and verified match
                counts, precision (exact ground-truth transfer), keypoint localisation
                bias and RMS of correct matches, verification time;
2. end_to_end - full pipeline (features -> exhaustive matching -> verification ->
                tracks -> incremental SfM) for several variants: camera accuracy after
                Sim(3) alignment, point-to-surface distance, gross points, track
                consistency, timings; plus self-calibration of (fx, fy, cx, cy) by BA on
                the image-based reconstruction.

Trial k uses seed ``trial_seed_base + k`` for the scene textures, sensor noise and all
RANSAC draws. Usage (repository root):
    python experiments/phase3_images.py            # full run
    python experiments/phase3_images.py --quick    # 1 trial, fewer variants (smoke test)
    python experiments/phase3_images.py --figures-only
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

from mv3d.camera.pinhole import Intrinsics, PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.rendered import point_to_surface_distance, render_scene  # noqa: E402
from mv3d.datasets.synthetic import build_cameras  # noqa: E402
from mv3d.evaluation.correspondence import match_residuals, track_ground_truth  # noqa: E402
from mv3d.evaluation.reconstruction import align_to_ground_truth  # noqa: E402
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.features.detection import detect  # noqa: E402
from mv3d.geometry.rotations import rotation_error_deg  # noqa: E402
from mv3d.matching.pairwise import match_descriptors, verify_pair  # noqa: E402
from mv3d.optimization.bundle_adjustment import bundle_adjust  # noqa: E402
from mv3d.sfm.pipeline import merge_pipeline_options, run_image_sfm  # noqa: E402

FIELDS = ["study", "variant", "metric", "value", "group", "trial", "seed"]


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = copy.deepcopy(v)
    return d


def render(cfg, seed, render_overrides=None):
    c = copy.deepcopy(cfg)
    c["seed"] = int(seed)
    if render_overrides:
        deep_update(c["render"], render_overrides)
    cams = [PinholeCamera.from_dataset_camera(k) for k in build_cameras(c["dataset"])]
    return render_scene(c, cams), cams


def add(rows, base, variant, metrics):
    for k, v in metrics.items():
        rows.append(base | {"variant": variant, "metric": k, "value": float(v)})


# --------------------------------------------------------------------------- 1. matching
def study_pairs(n_cams_per_ring: int, separations, cross_ring: bool):
    """(group name, [(i, j), ...]) with group = viewpoint change between the two cameras."""
    n = n_cams_per_ring
    groups = []
    for s in separations:
        pairs = [(r * n + i, r * n + (i + s) % n) for r in (0, 1) for i in range(n)]
        groups.append((f"same_ring_{22.5 * s:g}deg", pairs))
    if cross_ring:
        groups.append(("cross_ring", [(i, i + n) for i in range(n)]))
    return groups


def matching_study(cfg, p3, trials, rows, quick):
    s = p3["matching_study"]
    thr = p3["correct_threshold_px"]
    mo = p3["pipeline"]["matching"]
    n_ring = int(cfg["dataset"]["trajectory"]["rings"][0][0])
    variants = list(s["variants"].items())[: (2 if quick else None)]
    for k in range(trials):
        seed = p3["trial_seed_base"] + k
        scene, cams = render(cfg, seed)
        groups = study_pairs(n_ring, s["separations"], s["cross_ring"])
        for vname, fopt in variants:
            fo = dict(p3["pipeline"]["features"]) | fopt
            feats = [detect(v.image, fo["method"], fo["max_features"], fo.get("correct_offset", True),
                            fo["contrast_threshold"]) for v in scene.views]
            base = {"study": "matching", "trial": k, "seed": seed}
            add(rows, base | {"group": "all"}, vname, {"keypoints_per_image": np.mean([len(f) for f in feats])})
            for ratio in s["ratios"]:
                for gname, pairs in groups:
                    agg = defaultdict(list)
                    resid = []
                    rng = stream_rng(seed, f"matching_{vname}_{ratio}_{gname}")
                    for i, j in pairs:
                        m = match_descriptors(feats[i], feats[j], ratio, mo["mutual"])
                        r, vis = match_residuals(scene.faces, cams[i], cams[j], feats[i].uv[m[:, 0]],
                                                 feats[j].uv[m[:, 1]])
                        ok = vis & (np.linalg.norm(np.nan_to_num(r, nan=np.inf), axis=1) <= thr)
                        vp = verify_pair(feats[i], feats[j], cams[i].intrinsics, cams[j].intrinsics, m, i, j,
                                         mo["threshold_px"], rng, mo["solver"], mo["min_inliers"], mo["confidence"],
                                         mo["max_iterations"])
                        agg["putative"].append(len(m))
                        agg["putative_correct"].append(int(ok.sum()))
                        agg["verified"].append(int(vp.inliers.sum()))
                        agg["verified_correct"].append(int((vp.inliers & ok).sum()))
                        agg["pair_verified"].append(vp.R is not None)
                        agg["verify_time_s"].append(vp.time_s)
                        if ratio == 0.8:
                            resid.append(r[vp.inliers & ok])
                    put, putc = np.sum(agg["putative"]), np.sum(agg["putative_correct"])
                    ver, verc = np.sum(agg["verified"]), np.sum(agg["verified_correct"])
                    met = {
                        "putative_per_pair": put / len(pairs), "putative_precision": putc / max(put, 1),
                        "verified_per_pair": ver / len(pairs), "verified_precision": verc / max(ver, 1),
                        "verified_correct_per_pair": verc / len(pairs),
                        "recall_of_correct_putative": verc / max(putc, 1),
                        "pairs_verified_fraction": float(np.mean(agg["pair_verified"])),
                        "verify_time_ms_per_pair": 1e3 * float(np.mean(agg["verify_time_s"])),
                    }
                    if resid:
                        R = np.concatenate(resid)
                        if R.size:
                            met |= {"residual_mean_u_px": R[:, 0].mean(), "residual_mean_v_px": R[:, 1].mean(),
                                    "residual_rms_u_px": np.sqrt(np.mean(R[:, 0] ** 2)),
                                    "residual_rms_v_px": np.sqrt(np.mean(R[:, 1] ** 2)),
                                    "residual_median_norm_px": float(np.median(np.linalg.norm(R, axis=1))),
                                    "residual_count": R.shape[0]}
                    add(rows, base | {"group": f"{gname}|ratio={ratio}"}, vname, met)
            print(f"  matching trial {k} {vname} done", flush=True)


# --------------------------------------------------------------------------- 2. end to end
def evaluate(scene, cams, res, thr, gross_m):
    rec = res.reconstruction
    out = {"registered_fraction": float(rec.registered.mean()), "num_tracks": res.tracks.mask.shape[0],
           "tracks_inconsistent_dropped": res.tracks.num_inconsistent,
           "pairs_verified": sum(p.R is not None for p in res.pairs),
           "keypoints_per_image": float(np.mean([len(f) for f in res.features]))}
    for k, v in res.timings_s.items():
        out[f"time_{k}_s"] = v
    _, cons = track_ground_truth(scene.faces, cams, res.tracks.uv, res.tracks.mask, thr)
    out["track_consistency"] = float(cons.mean())
    valid = rec.valid_points
    out["num_points"] = int(valid.sum())
    out["reconstructed_track_consistency"] = float(cons[valid].mean()) if valid.any() else float("nan")
    if rec.registered.sum() < 3:
        return out, None
    gtC = np.stack([c.center for c in cams])
    sim = align_to_ground_truth(rec.R_cw, rec.t_cw, rec.registered, gtC)
    rot, cen = [], []
    for v in np.flatnonzero(rec.registered):
        Ra, ta = sim.apply_pose(rec.R_cw[v], rec.t_cw[v])
        rot.append(rotation_error_deg(Ra, cams[v].R_cw))
        cen.append(np.linalg.norm(-Ra.T @ ta - gtC[v]))
    d = point_to_surface_distance(scene.faces, sim.apply(rec.points[valid]))
    regs = np.flatnonzero(rec.registered)
    used = rec.obs[np.ix_(valid, regs)]
    err = []
    for ci, v in enumerate(regs):
        m = used[:, ci]
        if m.any():
            p = PinholeCamera(cams[v].intrinsics, rec.R_cw[v], rec.t_cw[v]).project(rec.points[valid][m])
            err.append(np.sum((p.uv - res.tracks.uv[valid][m, v]) ** 2, axis=1))
    out |= {"rotation_err_deg_median": np.median(rot), "rotation_err_deg_max": np.max(rot),
            "center_err_m_median": np.median(cen), "center_err_m_max": np.max(cen),
            "surface_dist_m_median": np.median(d), "surface_dist_m_p90": np.percentile(d, 90),
            "surface_dist_m_p99": np.percentile(d, 99), "fraction_points_within_5mm": float(np.mean(d < 0.005)),
            "gross_error_points": float(np.sum(d > gross_m)),
            "reproj_rms_px": float(np.sqrt(np.mean(np.concatenate(err)) / 2.0)),
            "observations": int(used.sum())}
    return out, sim


def self_calibration(res, cams, sc_cfg):
    rec = res.reconstruction
    regs = np.flatnonzero(rec.registered)
    pts = np.flatnonzero(rec.valid_points)
    k0 = cams[0].intrinsics
    kp = Intrinsics(k0.fx * (1 + sc_cfg["fx_rel"]), k0.fy * (1 + sc_cfg["fy_rel"]), k0.cx + sc_cfg["cx_px"],
                    k0.cy + sc_cfg["cy_px"], k0.width, k0.height)
    p, c = np.nonzero(rec.obs[np.ix_(pts, regs)])
    col = {int(v): i for i, v in enumerate(regs)}
    cl = [PinholeCamera(kp, rec.R_cw[v], rec.t_cw[v]) for v in regs]
    r = bundle_adjust(cl, rec.points[pts], c, p, res.tracks.uv[pts[p], regs[c]],
                      fixed_cameras=[col[rec.init_pair[0]]], scale_camera=col[rec.init_pair[1]],
                      refine_intrinsics=True, loss="cauchy", loss_scale_px=1.0, max_iter=200)
    kr = r.cameras[0].intrinsics
    return {"fx_err_px": abs(kr.fx - k0.fx), "fy_err_px": abs(kr.fy - k0.fy), "cx_err_px": abs(kr.cx - k0.cx),
            "cy_err_px": abs(kr.cy - k0.cy), "time_s": r.time_s}


def end_to_end(cfg, p3, trials, rows, quick, examples):
    s = p3["end_to_end"]
    variants = list(s["variants"].items())[: (2 if quick else None)]
    for k in range(trials):
        seed = p3["trial_seed_base"] + k
        for vname, ov in variants:
            ov = copy.deepcopy(ov)
            scene, cams = render(cfg, seed, ov.pop("render", None))
            opts = deep_update(merge_pipeline_options(copy.deepcopy(p3["pipeline"])), ov)
            res = run_image_sfm([v.image for v in scene.views], [c.intrinsics for c in cams],
                                stream_rng(seed, "pipeline"), opts)
            met, sim = evaluate(scene, cams, res, p3["correct_threshold_px"], p3["gross_error_m"])
            base = {"study": "end_to_end", "group": "", "trial": k, "seed": seed}
            add(rows, base, vname, met)
            if vname == "sift" and res.reconstruction.registered.sum() >= 3:
                add(rows, base, "sift_self_calibration", self_calibration(res, cams, s["self_calibration"]))
                if k == 0:
                    rec = res.reconstruction
                    examples["sift"] = {
                        "points": sim.apply(rec.points[rec.valid_points]),
                        "centers_est": np.stack([sim.apply_pose(rec.R_cw[v], rec.t_cw[v])[0].T
                                                 @ -sim.apply_pose(rec.R_cw[v], rec.t_cw[v])[1]
                                                 for v in np.flatnonzero(rec.registered)]),
                        "centers_gt": np.stack([c.center for c in cams]),
                        "faces": scene.faces, "image": scene.views[0].image,
                        "surface_dist": point_to_surface_distance(scene.faces, sim.apply(rec.points[rec.valid_points])),
                    }
            print(f"  end_to_end trial {k} {vname}: registered {met['registered_fraction']:.2f}, "
                  f"{met.get('num_points', 0)} points, {res.timings_s['total']:.0f} s", flush=True)


# --------------------------------------------------------------------------- outputs
def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["study"], r["variant"], r["metric"], r["group"])].append(r["value"])
    out = []
    for key, vals in sorted(groups.items()):
        v = np.asarray(vals, float)
        fin = v[np.isfinite(v)]
        out.append({"study": key[0], "variant": key[1], "metric": key[2], "group": key[3], "n": int(v.size),
                    "median": float(np.median(fin)) if fin.size else None,
                    "mean": float(np.mean(fin)) if fin.size else None,
                    "min": float(np.min(fin)) if fin.size else None,
                    "max": float(np.max(fin)) if fin.size else None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase3.yaml")
    ap.add_argument("--quick", action="store_true", help="1 trial, first 2 variants per study")
    ap.add_argument("--only", choices=["matching", "end_to_end"], action="append")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    p3 = cfg["phase3"]
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / p3["output_dir"]
    fig_dir = (out_dir / "figures") if args.out_dir else REPO_ROOT / p3["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        from mv3d.visualization.phase3 import make_phase3_figures

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
        ex_path = out_dir / "example_sift.npz"
        example = None
        if ex_path.exists():
            z = np.load(ex_path)
            example = {k: z[k] for k in z.files}
        for path in make_phase3_figures(summary, example, fig_dir):
            print(f"wrote {path}")
        return 0
    studies = args.only or ["matching", "end_to_end"]
    rows: list[dict] = []
    examples: dict = {}
    t0 = time.perf_counter()
    if "matching" in studies:
        print("[matching]", flush=True)
        matching_study(cfg, p3, 1 if args.quick else int(p3["matching_study"]["trials"]), rows, args.quick)
    if "end_to_end" in studies:
        print("[end_to_end]", flush=True)
        end_to_end(cfg, p3, 1 if args.quick else int(p3["end_to_end"]["trials"]), rows, args.quick, examples)
    elapsed = time.perf_counter() - t0
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps({
        "description": "Phase 3 image-based experiments on rendered scenes", "config": p3, "quick": args.quick,
        "studies": studies, "elapsed_s": elapsed, "opencv_version": cv2.__version__,
        "system": collect_system_info(REPO_ROOT), "summary": summary}, indent=2), encoding="utf-8")
    if "sift" in examples:
        ex = examples["sift"]
        np.savez_compressed(out_dir / "example_sift.npz",
                            **{k: v for k, v in ex.items() if k != "faces"})
    if not args.no_figures:
        from mv3d.visualization.phase3 import make_phase3_figures

        for path in make_phase3_figures(summary, examples.get("sift"), fig_dir):
            print(f"wrote {path}")
    print(f"{len(rows)} result rows in {elapsed:.1f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
