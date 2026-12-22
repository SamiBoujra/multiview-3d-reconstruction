"""Phase 2 experiments: bundle adjustment and incremental SfM on synthetic data.

Studies (configuration: ``configs/phase2.yaml``):

1. ba_validation - BA from perturbed ground truth: our dense-Schur LM vs an
                   independent SciPy solver (same cost?), chi-square check of the
                   final cost, accuracy vs triangulation with known cameras;
2. sfm_noise     - full incremental SfM vs pixel noise; references: triangulation
                   with the true cameras ("known poses") and the same-cost BA started
                   from the ground truth on the same observations (optimisation gap);
3. sfm_outliers  - SfM vs outlier fraction for squared / Huber / Cauchy BA losses,
                   and Cauchy with tracks of >= 3 views only;
4. ba_strategy   - no BA vs final BA only vs BA after every registration;
5. layouts       - single ring (8, 16 cameras) vs two rings: calibrated SfM accuracy,
                   self-calibration of (fx, fy, cx, cy) by BA, and the null-space
                   dimension of the BA Jacobian (local observability).

SfM thresholds follow the noise level (``noise_adaptive`` in the config).
Every number comes from a seeded run (trial k: seed = trial_seed_base + k; RANSAC
uses the named stream "sfm" of that seed).

Usage (from the repository root):
    python experiments/phase2_sfm.py            # full run
    python experiments/phase2_sfm.py --quick    # 2 trials per setting, smoke test
    python experiments/phase2_sfm.py --only noise --only layouts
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

from mv3d.camera.pinhole import Intrinsics, PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.synthetic import generate_synthetic_dataset  # noqa: E402
from mv3d.datasets.tracks import dense_tracks  # noqa: E402
from mv3d.evaluation.metrics import rmse  # noqa: E402
from mv3d.evaluation.reconstruction import align_to_ground_truth, evaluate_reconstruction  # noqa: E402
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.geometry.rotations import so3_exp  # noqa: E402
from mv3d.geometry.triangulation import triangulate  # noqa: E402
from mv3d.optimization.bundle_adjustment import bundle_adjust, observation_arrays  # noqa: E402
from mv3d.optimization.observability import full_jacobian, null_space_dimension  # noqa: E402
from mv3d.optimization.scipy_reference import scipy_bundle_adjust  # noqa: E402
from mv3d.sfm.incremental import merge_options, run_incremental_sfm  # noqa: E402

FIELDS = ["study", "method", "metric", "value", "sigma_px", "outlier_fraction", "layout", "trial", "seed", "time_s"]


# --------------------------------------------------------------------------- helpers
def make_dataset(cfg, seed, sigma, outlier_fraction=0.0, trajectory=None, num_points=None):
    c = copy.deepcopy(cfg)
    c["seed"] = int(seed)
    c["dataset"]["noise"]["sigma_px"] = float(sigma)
    c["dataset"]["outliers"]["fraction"] = float(outlier_fraction)
    if trajectory:
        c["dataset"]["trajectory"].update(trajectory)
    if num_points:
        c["dataset"]["scene"]["num_points"] = int(num_points)
    ds = generate_synthetic_dataset(c)
    cams = [PinholeCamera.from_dataset_camera(k) for k in ds.cameras]
    return ds, cams, dense_tracks(ds)


def gt_arrays(ds):
    return ([c.R_cw for c in ds.cameras], np.stack([c.center_w for c in ds.cameras]))


def known_pose_rmse(cams, tr, X_gt):
    """Triangulation (DLT + LM) with the true cameras on the true inlier observations."""
    m = tr.mask & ~tr.is_outlier
    X = triangulate(cams, tr.uv, m, "dlt+lm")
    ok = m.sum(1) >= 2
    return rmse(np.linalg.norm(X[ok] - X_gt[ok], axis=1))


def same_cost_reference(rec, cams_gt, ds, tr, opts):
    """BA started from the ground truth on the reconstruction's observations, same cost.

    Uses the SfM's own robust loss and scale, so both solutions minimise the identical
    function. Returns ``(point_rmse_m, gap_m)``: the reference solution's aligned point
    RMSE and the RMS distance between SfM and reference points (both aligned to the
    ground truth). A gap far below the error means SfM reached the same minimum as an
    optimiser started at the truth.
    """
    regs = np.flatnonzero(rec.registered)
    pts = np.flatnonzero(rec.valid_points & (rec.obs[:, regs].sum(1) >= 2))
    p, c = np.nonzero(rec.obs[np.ix_(pts, regs)])
    col = {int(v): i for i, v in enumerate(regs)}
    res = bundle_adjust([cams_gt[v] for v in regs], ds.points3d[pts], c, p, tr.uv[pts[p], regs[c]],
                        fixed_cameras=[col[rec.init_pair[0]]], scale_camera=col[rec.init_pair[1]],
                        loss=opts["ba"]["loss"], loss_scale_px=opts["ba"]["loss_scale_px"], max_iter=200,
                        ftol=1e-12)
    gt_R, gt_C = gt_arrays(ds)
    R_ref = np.stack([k.R_cw for k in res.cameras])
    t_ref = np.stack([k.t_cw for k in res.cameras])
    X_ref = align_to_ground_truth(R_ref, t_ref, np.ones(regs.size, bool), gt_C[regs]).apply(res.points)
    X_sfm = align_to_ground_truth(rec.R_cw, rec.t_cw, rec.registered, gt_C).apply(rec.points[pts])
    return (rmse(np.linalg.norm(X_ref - ds.points3d[pts], axis=1)),
            rmse(np.linalg.norm(X_sfm - X_ref, axis=1)))


def adapted_options(p2, sigma):
    """SfM options with pixel thresholds and loss scale set from the noise level."""
    na = p2["noise_adaptive"]
    thr = max(na["min_px"], na["sigma_multiple"] * sigma)
    opts = merge_options(copy.deepcopy(p2["sfm"]))
    opts["ransac"]["essential_threshold_px"] = thr
    opts["ransac"]["pnp_threshold_px"] = thr
    opts["triangulation"]["threshold_px"] = thr
    opts["filter"]["max_reproj_px"] = thr
    opts["ba"]["loss_scale_px"] = max(na["min_loss_scale_px"], na["loss_scale_sigma_multiple"] * sigma)
    return opts


def run_sfm(p2, ds, tr, seed, sigma, options=None):
    """Run SfM with noise-adapted thresholds plus ``options`` overrides; returns (rec, metrics, K, opts)."""
    opts = adapted_options(p2, sigma)
    for k, v in (options or {}).items():
        opts[k].update(v)
    K = [PinholeCamera.from_dataset_camera(k).intrinsics for k in ds.cameras]
    t0 = time.perf_counter()
    rec = run_incremental_sfm(K, tr.uv, tr.mask, stream_rng(int(seed), "sfm"), opts)
    dt = time.perf_counter() - t0
    gt_R, gt_C = gt_arrays(ds)
    met = evaluate_reconstruction(rec.R_cw, rec.t_cw, rec.registered, rec.points, rec.obs, gt_R, gt_C,
                                  ds.points3d, tr.mask, tr.is_outlier, tr.uv, K, p2["gross_error_m"])
    met["time_s"] = dt
    met["ba_time_s"] = rec.timings_s.get("bundle_adjustment", 0.0)
    met["init_pair_time_s"] = rec.timings_s.get("init_pair", 0.0)
    met["registration_time_s"] = rec.timings_s.get("registration", 0.0)
    return rec, met, K, opts


SFM_METRICS = ["registered_fraction", "completeness", "rotation_err_deg_median", "rotation_err_deg_max",
               "center_err_m_median", "center_err_m_max", "point_rmse_m", "point_err_m_median", "point_err_m_p99",
               "gross_error_points",
               "reproj_rms_px", "outlier_contamination", "inlier_recall", "num_points", "time_s", "ba_time_s",
               "init_pair_time_s", "registration_time_s"]


def add(rows, base, method, metrics: dict, keys=None):
    for k in keys or metrics:
        rows.append(base | {"method": method, "metric": k, "value": float(metrics[k])})


# --------------------------------------------------------------------------- studies
def ba_validation(cfg, p2, trials, rows):
    s = p2["ba_validation"]
    pert = s["perturbation"]
    for sigma in s["sigmas_px"]:
        for k in range(trials):
            seed = p2["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, sigma)
            rng = stream_rng(seed, "ba_perturbation")
            init = [cams[0]] + [c.with_pose(so3_exp(rng.normal(0, pert["rotation_rad"], 3)) @ c.R_cw,
                                            c.t_cw + rng.normal(0, pert["translation_m"], 3)) for c in cams[1:]]
            X0 = ds.points3d + rng.normal(0, pert["points_m"], ds.points3d.shape)
            ci, pi, uv = observation_arrays(tr.mask, tr.uv)
            ours = bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0], scale_camera=1, max_iter=100)
            ref = scipy_bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0])
            M, N, C = ci.size, ds.num_points, len(cams)
            dof = 2 * M - (6 * C + 3 * N - 7)
            gt_R, gt_C = gt_arrays(ds)
            R = np.stack([c.R_cw for c in ours.cameras])
            t = np.stack([c.t_cw for c in ours.cameras])
            met = evaluate_reconstruction(R, t, np.ones(C, bool), ours.points, tr.mask, gt_R, gt_C, ds.points3d,
                                          tr.mask, tr.is_outlier)
            base = {"study": "ba_validation", "sigma_px": sigma, "outlier_fraction": 0.0, "layout": "",
                    "trial": k, "seed": seed}
            add(rows, base | {"time_s": ours.time_s}, "ours_dense_schur_lm", {
                "final_cost": ours.final_cost, "chi2_ratio": ours.final_cost / (sigma**2 * dof),
                "iterations": ours.iterations, "time_s": ours.time_s,
                "point_rmse_m": met["point_rmse_m"], "center_err_m_median": met["center_err_m_median"],
                "rotation_err_deg_median": met["rotation_err_deg_median"]})
            add(rows, base | {"time_s": ref["time_s"]}, "scipy_trf_fd", {
                "final_cost": ref["cost"], "rel_cost_diff_vs_ours": (ref["cost"] - ours.final_cost) / ours.final_cost,
                "nfev": ref["nfev"], "time_s": ref["time_s"]})
            add(rows, base, "known_poses_dlt+lm", {"point_rmse_m": known_pose_rmse(cams, tr, ds.points3d)})
        print(f"  ba_validation sigma={sigma} done", flush=True)


def sfm_noise(cfg, p2, trials, rows):
    s = p2["sfm_noise"]
    for sigma in s["sigmas_px"]:
        for k in range(trials):
            seed = p2["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, sigma)
            rec, met, _, opts = run_sfm(p2, ds, tr, seed, sigma)
            base = {"study": "sfm_noise", "sigma_px": sigma, "outlier_fraction": 0.0, "layout": "", "trial": k,
                    "seed": seed, "time_s": met["time_s"]}
            add(rows, base, "sfm_every_cauchy", met, SFM_METRICS)
            add(rows, base, "known_poses_dlt+lm", {"point_rmse_m": known_pose_rmse(cams, tr, ds.points3d)})
            if rec.registered.sum() >= 3:
                ref_rmse, gap = same_cost_reference(rec, cams, ds, tr, opts)
                add(rows, base, "same_cost_ba_from_gt", {"point_rmse_m": ref_rmse, "sfm_gap_m": gap})
        print(f"  sfm_noise sigma={sigma} done", flush=True)


def sfm_outliers(cfg, p2, trials, rows):
    s = p2["sfm_outliers"]
    for frac in s["fractions"]:
        variants = [(f"sfm_every_{loss}", {"ba": {"loss": loss}}) for loss in s["losses"]]
        variants += [(f"sfm_every_{name}", ov) for name, ov in s.get("extra_variants", {}).items()]
        for vi, (method, overrides) in enumerate(variants):
            for k in range(trials):
                seed = p2["trial_seed_base"] + k
                ds, cams, tr = make_dataset(cfg, seed, s["sigma_px"], frac)
                rec, met, _, _ = run_sfm(p2, ds, tr, seed, s["sigma_px"], overrides)
                base = {"study": "sfm_outliers", "sigma_px": s["sigma_px"], "outlier_fraction": frac, "layout": "",
                        "trial": k, "seed": seed, "time_s": met["time_s"]}
                add(rows, base, method, met, SFM_METRICS)
                if vi == 0:
                    add(rows, base, "known_poses_dlt+lm", {"point_rmse_m": known_pose_rmse(cams, tr, ds.points3d)})
        print(f"  sfm_outliers fraction={frac} done", flush=True)


def ba_strategy(cfg, p2, trials, rows):
    s = p2["ba_strategy"]
    for mode in s["modes"]:
        for k in range(trials):
            seed = p2["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, s["sigma_px"], s["outlier_fraction"])
            rec, met, _, _ = run_sfm(p2, ds, tr, seed, s["sigma_px"], {"ba": {"mode": mode}})
            base = {"study": "ba_strategy", "sigma_px": s["sigma_px"], "outlier_fraction": s["outlier_fraction"],
                    "layout": "", "trial": k, "seed": seed, "time_s": met["time_s"]}
            add(rows, base, f"ba_{mode}", met, SFM_METRICS)
        print(f"  ba_strategy mode={mode} done", flush=True)


def layouts(cfg, p2, trials, rows, observability_out):
    s = p2["layouts"]
    ip = s["intrinsics_perturbation"]
    for name, traj in s["variants"].items():
        # Local observability at the ground truth (deterministic, one dataset).
        ds, cams, tr = make_dataset(cfg, p2["trial_seed_base"], 0.0, trajectory=traj,
                                    num_points=s["observability_points"])
        ci, pi, _ = observation_arrays(tr.mask, tr.uv)
        obs = {}
        for wi in (False, True):
            J = full_jacobian(cams, ds.points3d, ci, pi, wi)
            k_null, sv, vecs = null_space_dimension(J)
            entry = {"nullity": k_null, "smallest_nonzero_rel_sv": float(sv[-k_null - 1] / sv[0]),
                     "num_parameters": int(J.shape[1])}
            if wi:
                # How much of each intrinsic parameter lies in the null space (0 = observable).
                entry["intrinsics_null_component"] = dict(zip(
                    ["fx", "fy", "cx", "cy"], [float(x) for x in np.linalg.norm(vecs[-4:], axis=1)]))
            obs["with_intrinsics" if wi else "poses_points"] = entry
        observability_out[name] = obs
        for k in range(trials):
            seed = p2["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, s["sigma_px"], trajectory=traj)
            rec, met, K, _ = run_sfm(p2, ds, tr, seed, s["sigma_px"])
            base = {"study": "layouts", "sigma_px": s["sigma_px"], "outlier_fraction": 0.0, "layout": name,
                    "trial": k, "seed": seed, "time_s": met["time_s"]}
            add(rows, base, "sfm_every_cauchy", met, SFM_METRICS)
            add(rows, base, "known_poses_dlt+lm", {"point_rmse_m": known_pose_rmse(cams, tr, ds.points3d)})
            # Self-calibration: start from the SfM result with perturbed intrinsics.
            if rec.registered.sum() >= 3:
                k0 = K[0]
                kp = Intrinsics(k0.fx * (1 + ip["fx_rel"]), k0.fy * (1 + ip["fy_rel"]), k0.cx + ip["cx_px"],
                                k0.cy + ip["cy_px"], k0.width, k0.height)
                regs = np.flatnonzero(rec.registered)
                pts = np.flatnonzero(rec.valid_points)
                p, c = np.nonzero(rec.obs[np.ix_(pts, regs)])
                col = {int(v): i for i, v in enumerate(regs)}
                cl = [PinholeCamera(kp, rec.R_cw[v], rec.t_cw[v]) for v in regs]
                res = bundle_adjust(cl, rec.points[pts], c, p, tr.uv[pts[p], regs[c]],
                                    fixed_cameras=[col[rec.init_pair[0]]], scale_camera=col[rec.init_pair[1]],
                                    refine_intrinsics=True, max_iter=200)
                kr = res.cameras[0].intrinsics
                add(rows, base | {"time_s": res.time_s}, "self_calibration_ba", {
                    "fx_err_px": abs(kr.fx - k0.fx), "fy_err_px": abs(kr.fy - k0.fy),
                    "cx_err_px": abs(kr.cx - k0.cx), "cy_err_px": abs(kr.cy - k0.cy),
                    "reproj_rms_px": res.final_rms_px})
        print(f"  layout {name} done", flush=True)


# --------------------------------------------------------------------------- outputs
def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        key = (r["study"], r["method"], r["metric"], r["sigma_px"], r["outlier_fraction"], r["layout"])
        groups[key].append(r["value"])
    out = []
    for key, vals in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        v = np.asarray(vals, dtype=float)
        fin = v[np.isfinite(v)]
        out.append({
            "study": key[0], "method": key[1], "metric": key[2], "sigma_px": key[3], "outlier_fraction": key[4],
            "layout": key[5], "n": int(v.size), "n_nonfinite": int((~np.isfinite(v)).sum()),
            "median": float(np.median(fin)) if fin.size else None,
            "mean": float(np.mean(fin)) if fin.size else None,
            "p90": float(np.percentile(fin, 90)) if fin.size else None,
            "min": float(np.min(fin)) if fin.size else None,
            "max": float(np.max(fin)) if fin.size else None,
        })
    return out


STUDIES = ("ba", "noise", "outliers", "strategy", "layouts")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase2.yaml")
    ap.add_argument("--quick", action="store_true", help="2 trials per setting (smoke test)")
    ap.add_argument("--only", choices=STUDIES, action="append")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from an existing summary.json")
    args = ap.parse_args(argv)

    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    p2 = cfg["phase2"]
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / p2["output_dir"]
    fig_dir = (out_dir / "figures") if args.out_dir else REPO_ROOT / p2["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        from mv3d.visualization.phase2 import make_phase2_figures

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
        for path in make_phase2_figures(summary, fig_dir):
            print(f"wrote {path}")
        return 0
    studies = args.only or list(STUDIES)
    rows: list[dict] = []
    observability: dict = {}
    t0 = time.perf_counter()
    plan = [("ba", ba_validation, "ba_validation"), ("noise", sfm_noise, "sfm_noise"),
            ("outliers", sfm_outliers, "sfm_outliers"), ("strategy", ba_strategy, "ba_strategy"),
            ("layouts", layouts, "layouts")]
    for name, fn, key in plan:
        if name in studies:
            print(f"[{name}]", flush=True)
            trials = 2 if args.quick else int(p2[key]["trials"])
            if name == "layouts":
                fn(cfg, p2, trials, rows, observability)
            else:
                fn(cfg, p2, trials, rows)
    elapsed = time.perf_counter() - t0

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps({
        "description": "Phase 2 BA / SfM experiments on synthetic data",
        "config": p2, "quick": args.quick, "studies": studies, "elapsed_s": elapsed,
        "observability": observability, "system": collect_system_info(REPO_ROOT), "summary": summary,
    }, indent=2), encoding="utf-8")
    if not args.no_figures:
        from mv3d.visualization.phase2 import make_phase2_figures

        for path in make_phase2_figures(summary, fig_dir):
            print(f"wrote {path}")
    print(f"{len(rows)} result rows in {elapsed:.1f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
