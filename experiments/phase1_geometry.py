"""Phase 1 experiments: accuracy and robustness of the geometric solvers.

Three studies on the synthetic data (ground truth known exactly):

1. noise sweep   - triangulation (known poses), PnP (known points), relative pose
                   (two views) vs pixel noise sigma; OpenCV solvers as references;
2. outlier sweep - non-robust vs RANSAC PnP / relative pose vs outlier fraction;
3. trajectory    - triangulation error per axis for single-ring vs two-ring orbits.

Every number comes from a seeded run: trial k uses seed ``trial_seed_base + k``
for the dataset and named RNG streams for RANSAC; OpenCV's RNG is reset with
``cv2.setRNGSeed`` before each OpenCV RANSAC call.

Usage (from the repository root):
    python experiments/phase1_geometry.py               # full run (several minutes)
    python experiments/phase1_geometry.py --quick       # 2 trials per setting, smoke test
    python experiments/phase1_geometry.py --only noise  # one study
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

from mv3d.camera.pinhole import PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.synthetic import generate_synthetic_dataset  # noqa: E402
from mv3d.datasets.tracks import dense_tracks  # noqa: E402
from mv3d.evaluation.metrics import (  # noqa: E402
    camera_center_error_m, point_errors_m, rmse, rotation_error_deg, translation_direction_error_deg,
)
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.geometry.epipolar import essential_8point, estimate_relative_pose, recover_pose  # noqa: E402
from mv3d.geometry.pnp import solve_pnp, solve_pnp_ransac  # noqa: E402
from mv3d.geometry.transforms import relative_pose  # noqa: E402
from mv3d.geometry.triangulation import triangulate  # noqa: E402


# --------------------------------------------------------------------------- helpers
def make_dataset(cfg, seed, sigma, outlier_fraction=0.0, trajectory=None):
    c = copy.deepcopy(cfg)
    c["seed"] = int(seed)
    c["dataset"]["noise"]["sigma_px"] = float(sigma)
    c["dataset"]["outliers"]["fraction"] = float(outlier_fraction)
    if trajectory:
        c["dataset"]["trajectory"].update(trajectory)
    ds = generate_synthetic_dataset(c)
    return ds, [PinholeCamera.from_dataset_camera(k) for k in ds.cameras], dense_tracks(ds)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def cv2_pose(ok, rvec, tvec):
    return (cv2.Rodrigues(rvec)[0], tvec.ravel()) if ok else None


def pair_data(cams, tr, i, j):
    m = tr.mask[:, i] & tr.mask[:, j]
    x1, _ = cams[i].normalized(tr.uv[m, i])
    x2, _ = cams[j].normalized(tr.uv[m, j])
    Rg, tg = relative_pose(cams[i].R_cw, cams[i].t_cw, cams[j].R_cw, cams[j].t_cw)
    return x1, x2, Rg, tg, tr.is_outlier[m, i] | tr.is_outlier[m, j]


def cv2_relative_pose(x1, x2, threshold, seed, method=cv2.RANSAC, conf=0.999):
    """OpenCV 5-point essential matrix + recoverPose on normalised coordinates (K = I)."""
    cv2.setRNGSeed(int(seed))
    E, mask = cv2.findEssentialMat(x1, x2, np.eye(3), method=method, prob=conf, threshold=threshold)
    if E is None or E.shape[0] < 3:
        return None, None
    E = E[:3]
    _, R, t, mask2 = cv2.recoverPose(E, x1, x2, np.eye(3), mask=mask)
    return (R, t.ravel()), (mask.ravel() > 0 if mask is not None else None)


def pose_errors(est, R_gt, t_gt):
    if est is None:
        return float("nan"), float("nan")
    return float(rotation_error_deg(est[0], R_gt)), camera_center_error_m(est[0], est[1], R_gt, t_gt)


def rel_errors(est, R_gt, t_gt):
    if est is None or est[0] is None:
        return float("nan"), float("nan")
    return float(rotation_error_deg(est[0], R_gt)), float(translation_direction_error_deg(est[1], t_gt))


def precision_recall(inliers, is_outlier):
    if inliers is None or inliers.sum() == 0:
        return float("nan"), float("nan")
    tp = (inliers & ~is_outlier).sum()
    return float(tp / inliers.sum()), float(tp / max((~is_outlier).sum(), 1))


# --------------------------------------------------------------------------- studies
def noise_sweep(cfg, p, trials, rows):
    s = p["noise_sweep"]
    for sigma in s["sigmas_px"]:
        for k in range(trials):
            seed = p["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, sigma)
            base = {"study": "noise", "sigma_px": sigma, "outlier_fraction": 0.0, "trial": k, "seed": seed}
            for method in ("dlt", "midpoint", "dlt+lm"):
                X, dt = timed(lambda: triangulate(cams, tr.uv, tr.mask, method))
                e = point_errors_m(X, ds.points3d)
                rows.append({**base, "task": "triangulation", "method": method, "metric": "point_rmse_m",
                             "value": rmse(e), "time_s": dt})
            for v, cam in enumerate(cams):
                m = tr.mask[:, v]
                X, uv = ds.points3d[m], tr.uv[m, v]
                cands = {
                    "ours_dlt": lambda: solve_pnp(cam, X, uv, refine=False),
                    "ours_dlt+lm": lambda: solve_pnp(cam, X, uv),
                    "cv2_iterative": lambda: cv2_pose(*cv2.solvePnP(X, uv, cam.intrinsics.K, None,
                                                                   flags=cv2.SOLVEPNP_ITERATIVE)),
                    "cv2_sqpnp": lambda: cv2_pose(*cv2.solvePnP(X, uv, cam.intrinsics.K, None,
                                                               flags=cv2.SOLVEPNP_SQPNP)),
                }
                for name, fn in cands.items():
                    est, dt = timed(fn)
                    re, ce = pose_errors(est, cam.R_cw, cam.t_cw)
                    rows.append({**base, "task": "pnp", "method": name, "camera": v, "metric": "rotation_deg",
                                 "value": re, "time_s": dt})
                    rows.append({**base, "task": "pnp", "method": name, "camera": v, "metric": "center_m",
                                 "value": ce, "time_s": dt})
            for i, j in s["camera_pairs"]:
                x1, x2, Rg, tg, _ = pair_data(cams, tr, i, j)
                f = cams[i].intrinsics.fx
                cands = {
                    "ours_8pt_linear": lambda: recover_pose(essential_8point(x1, x2), x1, x2)[:2],
                    "ours_8pt+lm": lambda: (lambda r: (r["R"], r["t"]))(
                        estimate_relative_pose(x1, x2, robust=False, refine=True)),
                    "cv2_5pt_ransac": lambda: cv2_relative_pose(x1, x2, 1.0 / f, seed)[0],
                    "cv2_5pt_usac_magsac": lambda: cv2_relative_pose(x1, x2, 1.0 / f, seed, cv2.USAC_MAGSAC)[0],
                }
                for name, fn in cands.items():
                    est, dt = timed(fn)
                    re, te = rel_errors(est, Rg, tg)
                    for metric, val in (("rotation_deg", re), ("t_direction_deg", te)):
                        rows.append({**base, "task": "relative_pose", "method": name, "pair": f"{i}-{j}",
                                     "metric": metric, "value": val, "time_s": dt})
        print(f"  noise sigma={sigma} done", flush=True)


def outlier_sweep(cfg, p, trials, rows):
    s = p["outlier_sweep"]
    conf, max_it = s["ransac_confidence"], s["ransac_max_iterations"]
    for frac in s["fractions"]:
        for k in range(trials):
            seed = p["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, s["sigma_px"], frac)
            base = {"study": "outliers", "sigma_px": s["sigma_px"], "outlier_fraction": frac, "trial": k,
                    "seed": seed}
            X, dt = timed(lambda: triangulate(cams, tr.uv, tr.mask, "dlt+lm"))
            e = point_errors_m(X, ds.points3d)
            rows.append({**base, "task": "triangulation", "method": "dlt+lm (non-robust)",
                         "metric": "point_median_m", "value": float(np.nanmedian(e)), "time_s": dt})
            for v in (0, 4):
                cam = cams[v]
                m = tr.mask[:, v]
                X, uv, out = ds.points3d[m], tr.uv[m, v], tr.is_outlier[m, v]
                rng = stream_rng(seed, f"pnp_ransac_{v}")
                ours = timed(lambda: solve_pnp_ransac(cam, X, uv, s["pnp_threshold_px"], rng, conf, max_it))
                cv2.setRNGSeed(int(seed))
                cvr = timed(lambda: cv2.solvePnPRansac(X, uv, cam.intrinsics.K, None,
                                                       reprojectionError=s["pnp_threshold_px"],
                                                       confidence=conf, iterationsCount=max_it))
                cv_in = np.zeros(len(X), bool)
                if cvr[0][0] and cvr[0][3] is not None:
                    cv_in[cvr[0][3].ravel()] = True
                results = {
                    "ours_non_robust": (timed(lambda: solve_pnp(cam, X, uv)), None, None),
                    "ours_ransac": ((ours[0].model, ours[1]), ours[0].inliers, ours[0].num_iterations),
                    "cv2_ransac": ((cv2_pose(*cvr[0][:3]), cvr[1]), cv_in, None),
                }
                for name, ((est, dt), inl, iters) in results.items():
                    re, ce = pose_errors(est, cam.R_cw, cam.t_cw)
                    pr, rc = precision_recall(inl, out) if inl is not None else (np.nan, np.nan)
                    for metric, val in (("rotation_deg", re), ("center_m", ce), ("inlier_precision", pr),
                                        ("inlier_recall", rc), ("iterations", iters if iters is not None else np.nan)):
                        rows.append({**base, "task": "pnp", "method": name, "camera": v, "metric": metric,
                                     "value": float(val), "time_s": dt})
            for i, j in s["camera_pairs"]:
                x1, x2, Rg, tg, out = pair_data(cams, tr, i, j)
                thr = s["essential_threshold_px"] / cams[i].intrinsics.fx
                rng = stream_rng(seed, f"e_ransac_{i}_{j}")
                nr = timed(lambda: estimate_relative_pose(x1, x2, robust=False))
                rb = timed(lambda: estimate_relative_pose(x1, x2, threshold=thr, rng=rng, confidence=conf,
                                                          max_iterations=max_it))
                cvr = timed(lambda: cv2_relative_pose(x1, x2, thr, seed, conf=conf))
                cvm = timed(lambda: cv2_relative_pose(x1, x2, thr, seed, cv2.USAC_MAGSAC, conf=conf))
                results = {
                    "ours_non_robust": ((nr[0]["R"], nr[0]["t"]), nr[1], None, None),
                    "ours_ransac": ((rb[0]["R"], rb[0]["t"]), rb[1], rb[0]["inliers"], rb[0]["num_iterations"]),
                    "cv2_5pt_ransac": (cvr[0][0], cvr[1], cvr[0][1], None),
                    "cv2_5pt_usac_magsac": (cvm[0][0], cvm[1], cvm[0][1], None),
                }
                for name, (est, dt, inl, iters) in results.items():
                    re, te = rel_errors(est, Rg, tg)
                    pr, rc = precision_recall(inl, out) if inl is not None else (np.nan, np.nan)
                    for metric, val in (("rotation_deg", re), ("t_direction_deg", te), ("inlier_precision", pr),
                                        ("inlier_recall", rc), ("iterations", iters if iters is not None else np.nan)):
                        rows.append({**base, "task": "relative_pose", "method": name, "pair": f"{i}-{j}",
                                     "metric": metric, "value": float(val), "time_s": dt})
        print(f"  outliers fraction={frac} done", flush=True)


def trajectory_study(cfg, p, trials, rows):
    s = p["trajectory_study"]
    for name, traj in s["variants"].items():
        for k in range(trials):
            seed = p["trial_seed_base"] + k
            ds, cams, tr = make_dataset(cfg, seed, s["sigma_px"], trajectory=traj)
            X = triangulate(cams, tr.uv, tr.mask, "dlt+lm")
            d = X - ds.points3d
            base = {"study": "trajectory", "sigma_px": s["sigma_px"], "outlier_fraction": 0.0, "trial": k,
                    "seed": seed, "task": "triangulation", "method": name}
            for axis, col in (("x", 0), ("y", 1), ("z", 2)):
                rows.append({**base, "metric": f"rmse_{axis}_m", "value": rmse(d[:, col]), "time_s": np.nan})
            rows.append({**base, "metric": "point_rmse_m", "value": rmse(np.linalg.norm(d, axis=1)),
                         "time_s": np.nan})
            rows.append({**base, "metric": "num_cameras", "value": float(len(cams)), "time_s": np.nan})
        print(f"  trajectory {name} done", flush=True)


# --------------------------------------------------------------------------- outputs
FIELDS = ["study", "task", "method", "metric", "value", "sigma_px", "outlier_fraction", "trial", "seed",
          "camera", "pair", "time_s"]


def summarize(rows):
    groups = defaultdict(list)
    times = defaultdict(list)
    for r in rows:
        key = (r["study"], r["task"], r["method"], r["metric"], r["sigma_px"], r["outlier_fraction"])
        groups[key].append(r["value"])
        if np.isfinite(r.get("time_s", np.nan)):
            times[key].append(r["time_s"])
    out = []
    for key, vals in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        v = np.asarray(vals, dtype=float)
        fin = v[np.isfinite(v)]
        out.append({
            "study": key[0], "task": key[1], "method": key[2], "metric": key[3], "sigma_px": key[4],
            "outlier_fraction": key[5], "n": int(v.size), "n_failed": int((~np.isfinite(v)).sum()),
            "median": float(np.median(fin)) if fin.size else None,
            "mean": float(np.mean(fin)) if fin.size else None,
            "p90": float(np.percentile(fin, 90)) if fin.size else None,
            "max": float(np.max(fin)) if fin.size else None,
            "median_time_ms": float(np.median(times[key]) * 1e3) if times[key] else None,
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--quick", action="store_true", help="2 trials per setting (smoke test)")
    ap.add_argument("--only", choices=["noise", "outliers", "trajectory"], action="append")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    p = cfg["phase1"]
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / p["output_dir"]
    fig_dir = (out_dir / "figures") if args.out_dir else REPO_ROOT / p["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    studies = args.only or ["noise", "outliers", "trajectory"]
    rows: list[dict] = []
    t0 = time.perf_counter()
    for name, fn, key in (("noise", noise_sweep, "noise_sweep"), ("outliers", outlier_sweep, "outlier_sweep"),
                          ("trajectory", trajectory_study, "trajectory_study")):
        if name in studies:
            print(f"[{name}]", flush=True)
            fn(cfg, p, 2 if args.quick else int(p[key]["trials"]), rows)
    elapsed = time.perf_counter() - t0

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps({
        "description": "Phase 1 geometry experiments on synthetic data",
        "config": p, "quick": args.quick, "studies": studies, "elapsed_s": elapsed,
        "opencv_version": cv2.__version__, "system": collect_system_info(REPO_ROOT), "summary": summary,
    }, indent=2), encoding="utf-8")
    if not args.no_figures:
        from mv3d.visualization.phase1 import make_phase1_figures

        for path in make_phase1_figures(summary, fig_dir):
            print(f"wrote {path}")
    print(f"{len(rows)} result rows in {elapsed:.1f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
