"""Phase 6, research question 6: dense reconstruction from two-view (learned) stereo depth maps.

Pipeline per scene (the Phase 4/5 scenes, seeds 4000 and 4001; ``phase6.reconstruction``):

    rendered images -> SIFT -> matching -> our verification -> our incremental SfM + BA
    -> for every view i: stereo partner j -> rectification (Phase 4) -> disparity
       (SGM census / OpenCV SGBM / RAFT-Stereo pretrained / RAFT-Stereo fine-tuned)
    -> depth in the rectified frame -> depth in view i (mv3d.stereo.reproject)
    -> multi-view consistency fusion (Phase 4 engine, Phase 5 settings) -> dense cloud

This is a dense reconstruction *assembled from learned two-view depth maps*, not an
end-to-end learned multi-view stereo network.

Partner j: the first of ``select_sources(cams, i, centre, partner_candidates)`` (sorted
by triangulation angle) for which view i is the rectified *left* image. Disparity range:
the sparse SfM points projected into the rectified pair, +- ``range_margin_px``. The
networks only saw non-negative disparities in training, so the right rectified image is
shifted by the lower end ``s`` of that range (``R'(x) = R(x - s)``, so ``u_R' = u_R + s``
and ``d' = d - s``), the network
predicts ``d' >= 0``, and ``d = d' + s``. Classical methods search ``[s, s + n)``
directly. Fusion neighbours: ``select_sources(..., 4)`` as in Phase 5, so consistency is
checked against the same views for every method.

Metrics: per-view depth-map accuracy against the exact depth of view i (within 2/5/20
mm, coverage, median error) and the fused cloud (precision / recall / F at 1-20 mm,
accuracy, completeness, Chamfer distance = mean accuracy distance + mean completeness
distance, point count), times. Ground-truth and SfM poses are evaluated separately.

Usage (repository root):
    python experiments/phase6_reconstruction.py [--quick] [--methods m1 m2 ...]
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
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from mv3d.camera.pinhole import PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.datasets.rendered import point_to_surface_distance  # noqa: E402
from mv3d.evaluation.dense import cloud_metrics, observed_surface_samples  # noqa: E402
from mv3d.mvs.fusion import fuse_depth_maps, voxel_downsample  # noqa: E402
from mv3d.mvs.views import select_sources  # noqa: E402
from mv3d.stereo.rectify import rectify_images, rectify_pair  # noqa: E402
from mv3d.stereo.reproject import rectified_depth_to_view  # noqa: E402
from phase4_dense import sparse_setup  # noqa: E402
from phase5_patchmatch import prepare, sfm_setup  # noqa: E402
from phase6_stereo import CLASSICAL, load_model, run_classical  # noqa: E402

FIELDS = ["study", "variant", "metric", "value", "group", "trial", "seed"]


def add(rows, base, variant, metrics, group=""):
    for k, v in metrics.items():
        if v is None or not np.isfinite(v):
            continue
        rows.append(base | {"variant": variant, "metric": k, "value": float(v), "group": group})


def partner(cams, i, center, n):
    for j in select_sources(cams, i, center, n):
        pr = rectify_pair(cams[i], cams[j])
        if not pr.swapped:
            return j, pr
    return None, None


def disparity_range(pr, points, margin):
    zl = pr.left.project(points)
    zr = pr.right.project(points)
    ok = zl.in_front & zr.in_front & pr.left.intrinsics.in_image(np.where(np.isfinite(zl.uv), zl.uv, -1.0))
    d = zl.uv[ok, 0] - zr.uv[ok, 0]
    lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)
    return int(np.floor(lo)) - margin, int(np.ceil(hi)) + margin


def shift_right(R, s):
    """``R'(x) = R(x - s)`` (integer ``s``): a match at ``u_R`` moves to ``u_R + s``, so ``d' = d - s``.

    ``cv2.warpAffine`` maps source to destination: translation ``+s`` gives ``dst(x) = src(x - s)``.
    """
    M = np.float32([[1, 0, s], [0, 1, 0]])
    return cv2.warpAffine(R, M, (R.shape[1], R.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)


def stereo_depth(method, pred, pr, L, R, vl, d_lo, d_hi):
    """Rectified left depth (NaN = none) and the time of the disparity computation."""
    n = d_hi - d_lo
    if method in CLASSICAL:
        n = int(np.ceil(n / 16.0) * 16)
        d, t = run_classical(method, L.astype(np.uint8), R.astype(np.uint8), d_lo, n, 1.0)
    else:
        Rs = shift_right(R, d_lo)
        dp, t = pred.timed(np.clip(L, 0, 255).astype(np.uint8), np.clip(Rs, 0, 255).astype(np.uint8))
        d = dp + d_lo
        d[(dp < -1) | (dp > n + 1)] = np.nan  # outside the sparse-point range
    d = np.where(vl, d, np.nan)
    return pr.disparity_to_depth(d), t


def run(cfg, p6, methods, rows, examples, quick, trials=None):
    rc = p6["reconstruction"]
    p4 = cfg["phase4"]
    fz = p4["mvs"]["fusion"]
    models = load_config(REPO_ROOT / "configs" / "neural_stereo.yaml")
    taus = [t / 1000.0 for t in fz["taus_mm"]]
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    preds = {m: load_model(m, models, dev) for m in methods if m not in CLASSICAL}
    if trials is None:
        trials = range(1 if quick else int(rc["trials"]))
    for k in trials:
        seed = int(rc["trial_seed_base"]) + k
        c, cams, scene = prepare(cfg, p4, seed)
        images = [v.image for v in scene.views]
        rec, sim, sparse, t_sfm = sfm_setup(cfg, p4, cams, scene, seed)
        setup = sparse_setup(sparse, cams, p4)
        gt_samples = observed_surface_samples(cams, [v.depth for v in scene.views],
                                              stride=int(fz["gt_samples"]["stride"]),
                                              min_views=int(fz["gt_samples"]["min_views"]),
                                              voxel=float(fz["gt_samples"]["voxel_m"]))
        base = {"study": "reconstruction", "trial": k, "seed": seed}
        add(rows, base, "setup", {"sfm_time_s": t_sfm, "registered": float(rec.registered.sum())})
        for pose in rc["poses"]:
            if pose == "ground_truth":
                idx, cams_p, setup_p = list(range(len(cams))), cams, setup
            else:
                idx = list(np.flatnonzero(rec.registered))
                cams_p = [PinholeCamera(cams[i].intrinsics, rec.R_cw[i], rec.t_cw[i]) for i in idx]
                setup_p = sparse_setup(rec.points[rec.valid_points], cams_p, p4)
            imgs_p = [images[i] for i in idx]
            srcs = [select_sources(cams_p, i, setup_p["center"], 4) for i in range(len(cams_p))]
            pairs = []
            for i in range(len(cams_p)):
                j, pr = partner(cams_p, i, setup_p["center"], int(rc["partner_candidates"]))
                if pr is None:
                    pairs.append(None)
                    continue
                L, R, vl, _ = rectify_images(pr, imgs_p[i], imgs_p[j])
                rng_ = disparity_range(pr, setup_p["points"], int(rc["range_margin_px"]))
                pairs.append((j, pr, L, R, vl, rng_))
            for method in methods:
                t0 = time.perf_counter()
                depths, t_disp = [], 0.0
                dm = defaultdict(list)
                for i in range(len(cams_p)):
                    if pairs[i] is None:
                        depths.append(np.full(images[0].shape, np.nan))
                        continue
                    j, pr, L, R, vl, (d_lo, d_hi) = pairs[i]
                    zr, t = stereo_depth(method, preds.get(method), pr, L, R, vl, d_lo, d_hi)
                    t_disp += t
                    z = rectified_depth_to_view(pr, zr, cams_p[i])
                    depths.append(z)
                    if pose == "ground_truth":
                        g = scene.views[idx[i]].depth
                        surf = np.isfinite(g)
                        e = np.abs(z - g)[surf]
                        ok = np.isfinite(e)
                        dm["coverage"].append(ok.mean())
                        for mm in (2, 5, 20):
                            dm[f"within_{mm}mm"].append(np.mean(np.where(ok, e, np.inf) <= mm / 1000))
                        dm["median_err_m"].append(np.median(e[ok]) if ok.any() else np.nan)
                        dm["background_estimates"].append(np.isfinite(z[~surf]).mean() if (~surf).any() else 0)
                t_depth = time.perf_counter() - t0
                if dm:
                    add(rows, base, f"{method}_{pose}", {f"depthmap_{m}": float(np.nanmedian(v)) for m, v in dm.items()},
                        "depth_maps")
                for mc in rc["min_consistent"]:
                    t1 = time.perf_counter()
                    fc = fuse_depth_maps(cams_p, depths, srcs, imgs_p, min_consistent=int(mc),
                                         max_rel_depth=float(fz["max_rel_depth"]),
                                         max_reproj_px=float(fz["max_reproj_px"]))
                    t_fuse = time.perf_counter() - t1
                    P = fc.points if pose == "ground_truth" else sim.apply(fc.points)
                    Pd, _ = voxel_downsample(P, float(fz["voxel_m"]))
                    met = cloud_metrics(Pd, scene.faces, gt_samples, taus)
                    if len(Pd):
                        da = point_to_surface_distance(scene.faces, Pd)
                        dc, _ = cKDTree(Pd).query(gt_samples, k=1)
                        met |= {"chamfer_m": float(da.mean() + dc.mean()), "accuracy_mean_m": float(da.mean()),
                                "completeness_mean_m": float(dc.mean())}
                    met |= {"time_depth_maps_s": t_depth, "time_disparity_s": t_disp, "time_fuse_s": t_fuse,
                            "views": len(cams_p)}
                    add(rows, base, f"{method}_{pose}", met, f"min_consistent={mc}")
                    if mc == 2 and f"{method}_{pose}" not in examples:
                        sub, _ = voxel_downsample(Pd, 0.01)
                        examples[f"{method}_{pose}"] = {"points": sub,
                                                        "dist": point_to_surface_distance(scene.faces, sub),
                                                        "trial": np.array(k)}
                print(f"  scene {k} {pose} {method}: depth maps {t_depth:.0f} s, F@5 "
                      f"{[r['value'] for r in rows if r['variant'] == f'{method}_{pose}' and r['trial'] == k and r['metric'] == 'fscore_5mm' and r['group'] == 'min_consistent=2'][-1]:.3f}",
                      flush=True)


def summarize(rows):
    acc = defaultdict(list)
    for r in rows:
        acc[(r["variant"], r["group"], r["metric"])].append(r["value"])
    out: dict = {}
    for (v, g, m), vals in acc.items():
        out.setdefault(v, {}).setdefault(g or "all", {})[m] = {
            "median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals),
            "values": [float(x) for x in vals]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "phase6.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--trials", nargs="+", type=int, default=None,
                    help="trial indices to run (default: all configured trials); the example clouds are saved "
                         "for the first trial run")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    p6 = cfg["phase6"]
    methods = args.methods or p6["reconstruction"]["methods"]
    out = Path(args.out_dir) if args.out_dir else REPO_ROOT / p6["output_dir"] / "reconstruction"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    examples: dict = {}
    t = time.perf_counter()
    run(cfg, p6, methods, rows, examples, args.quick, args.trials)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summarize(rows), indent=1))
    np.savez_compressed(out / "examples.npz", **{f"{k}::{kk}": vv for k, v in examples.items() for kk, vv in v.items()})
    print(f"{len(rows)} rows in {time.perf_counter() - t:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
