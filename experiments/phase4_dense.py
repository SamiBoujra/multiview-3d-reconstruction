"""Phase 4 experiments: dense reconstruction on rendered scenes, against exact ground truth.

Studies (configuration: ``configs/phase4.yaml``):

1. rectification - row alignment, disparity formula and resampling error of the
                   rectification, on converging ring pairs (first scene);
2. two_view      - parallel stereo rigs (baseline B along the left camera's x axis):
                   ZNCC block matching, SGM with census or ZNCC costs, OpenCV SGBM.
                   Disparity errors on non-occluded pixels, broken down by surface and
                   slant; pixel locking; depth error vs the prediction Z^2 sigma_d / (f B);
3. mvs           - plane-sweep depth maps for selected reference views (variants: plane
                   families, aggregation, number of sources, SGM), then fusion of all
                   views with ground-truth poses and with the Phase 3 SfM poses:
                   precision / recall / F-score of the fused cloud, and the sparse SfM
                   cloud for comparison.

Sweep ranges and the ground normal come from the sparse SfM points (aligned to the
ground-truth frame by the Sim(3) fit on camera centres when ground-truth poses are
used), never from ground-truth geometry.

Usage (repository root):
    python experiments/phase4_dense.py            # full run (~40 min)
    python experiments/phase4_dense.py --quick    # 1 trial, reduced studies
    python experiments/phase4_dense.py --figures-only
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mv3d.camera.pinhole import PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.rendered import (build_scene_faces, ground_truth_depth, point_to_surface_distance,  # noqa: E402
                                    render_scene, render_view, transfer)
from mv3d.datasets.synthetic import build_cameras  # noqa: E402
from mv3d.evaluation.dense import (cloud_metrics, depth_metrics, disparity_metrics,  # noqa: E402
                                   observed_surface_samples)
from mv3d.evaluation.reconstruction import align_to_ground_truth  # noqa: E402
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.mvs.fusion import fuse_depth_maps, voxel_downsample  # noqa: E402
from mv3d.mvs.plane_sweep import fronto_family, plane_sweep, world_plane_family  # noqa: E402
from mv3d.mvs.planes import dominant_planes, orient_towards  # noqa: E402
from mv3d.mvs.views import select_sources  # noqa: E402
from mv3d.sfm.pipeline import run_image_sfm  # noqa: E402
from mv3d.stereo import matching as M  # noqa: E402
from mv3d.stereo.rectify import rectify_images, rectify_pair  # noqa: E402

FIELDS = ["study", "variant", "metric", "value", "group", "trial", "seed"]
SLANT_BINS = [(0, 30), (30, 60), (60, 75), (75, 90)]
DEPTH_BINS = [(2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 4.5), (4.5, 5.0), (5.0, 6.0)]


def add(rows, base, variant, metrics, group=""):
    for k, v in metrics.items():
        if v is None:
            continue
        rows.append(base | {"variant": variant, "metric": k, "value": float(v), "group": group})


def scene_cfg(cfg, seed):
    c = copy.deepcopy(cfg)
    c["seed"] = int(seed)
    return c


def cameras(cfg):
    return [PinholeCamera.from_dataset_camera(k) for k in build_cameras(cfg["dataset"])]


def slant_map(faces, cam, depth, fid):
    H, W = depth.shape
    vv, uu = np.mgrid[0:H, 0:W]
    uv = np.column_stack([uu.ravel(), vv.ravel()]).astype(float)
    X = cam.backproject(uv, np.where(np.isfinite(depth), depth, 1.0).ravel()).reshape(H, W, 3)
    ray = X - cam.center
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    nrm = np.zeros((H, W, 3))
    for i, f in enumerate(faces):
        nrm[fid == i] = f.normal
    return np.degrees(np.arccos(np.clip(np.abs((ray * nrm).sum(-1)), 0, 1)))


# --------------------------------------------------------------------------- 1. rectification
def rectification_study(cfg, p4, rows):
    seed = p4["trial_seed_base"]
    c = scene_cfg(cfg, seed)
    cams = cameras(c)
    r = c["render"]
    faces = build_scene_faces(r["scene"], seed)
    rng = np.random.default_rng(0)
    X = np.concatenate([f.corners for f in faces])
    for a, b in p4["rectification"]["pairs"]:
        pr = rectify_pair(cams[a], cams[b])
        pl, pq = pr.left.project(X).uv, pr.right.project(X).uv
        z = pr.left.world_to_camera(X)[:, 2]
        va = render_view(faces, cams[a], r["supersample"], r["background"], 0.0, rng)
        vb = render_view(faces, cams[b], r["supersample"], r["background"], 0.0, rng)
        L, R, vl, vr = rectify_images(pr, va.image, vb.image)
        dl = render_view(faces, pr.left, r["supersample"], r["background"], 0.0, rng).image.astype(np.float32)
        e = np.abs(L - dl)[vl]
        add(rows, {"study": "rectification", "trial": 0, "seed": seed}, f"{a}-{b}", {
            "baseline_m": pr.baseline, "doffs_px": pr.doffs, "swapped": float(pr.swapped),
            "max_row_error_px": np.abs(pl[:, 1] - pq[:, 1]).max(),
            "max_disparity_formula_error_px": np.abs((pl[:, 0] - pq[:, 0]) - pr.depth_to_disparity(z)).max(),
            "valid_fraction_left": vl.mean(), "resample_mean_abs_dn": e.mean(),
            "resample_p99_abs_dn": np.percentile(e, 99)})


# --------------------------------------------------------------------------- 2. two-view stereo
def run_method(name, spec, L, R, d_min, nd, lr):
    t = time.perf_counter()
    if name == "opencv_sgbm":
        d = M.opencv_sgbm(L, R, d_min, nd, block=int(spec["block"]))
    else:
        vol = M.cost_volume(L, R, d_min, nd, spec["cost"], window=int(spec["window"]))
        inv = 2.0 if spec["cost"] == "zncc" else None
        if spec.get("sgm"):
            vol = M.sgm(vol, float(spec["P1"]), float(spec["P2"]), 8)
            inv = None
        d = M.select_disparity(vol, d_min, lr_check_px=lr, invalid_cost=inv)
    return d, time.perf_counter() - t


def two_view_study(cfg, p4, trials, rows, quick, examples):
    s = p4["two_view"]
    views = s["rig_views"][: (1 if quick else None)]
    methods = list(s["methods"].items())
    for k in range(trials):
        seed = p4["trial_seed_base"] + k
        c = scene_cfg(cfg, seed)
        cams = cameras(c)
        r = c["render"]
        faces = build_scene_faces(r["scene"], seed)
        rng = stream_rng(seed, "render_sensor_noise_two_view")
        for v in views:
            for B in s["baselines_m"]:
                left = cams[v]
                right = left.with_pose(left.R_cw, left.t_cw - np.array([B, 0.0, 0.0]))  # centre + B x_axis
                va = render_view(faces, left, r["supersample"], r["background"], r["sensor_noise_sigma"], rng)
                vb = render_view(faces, right, r["supersample"], r["background"], r["sensor_noise_sigma"], rng)
                pr = rectify_pair(left, right)
                L, R, vl, vr = rectify_images(pr, va.image, vb.image)
                z, fid = ground_truth_depth(faces, pr.left)
                dgt = pr.depth_to_disparity(z)
                H, W = z.shape
                vv, uu = np.mgrid[0:H, 0:W]
                _, vis = transfer(faces, pr.left, pr.right, np.column_stack([uu.ravel(), vv.ravel()]).astype(float),
                                  occlusion_tol=float(s["occlusion_tol"]))
                vis = vis.reshape(H, W) & np.isfinite(z) & vl
                slant = slant_map(faces, pr.left, z, fid)
                d_min = int(np.floor(pr.doffs)) - 2
                nd = int(np.ceil(pr.focal * B / float(s["min_depth_m"]))) + 4
                base = {"study": "two_view", "trial": k, "seed": seed}
                grp = f"B={B:g}"
                add(rows, base, "scene", {"nonoccluded_fraction": vis.mean(),
                                          "occluded_fraction": (np.isfinite(z) & ~vis).mean(),
                                          "num_disparities": nd}, grp)
                ex = {}
                for name, spec in methods:
                    d, t = run_method(name, spec, L, R, d_min, nd, s["lr_check_px"])
                    met = disparity_metrics(d, dgt, vis) | {"time_s": t}
                    e = d - dgt
                    for lab, m in (("ground", vis & (fid == 0)), ("boxes", vis & (fid > 0))):
                        ee = np.abs(e[m])
                        ok = np.isfinite(ee)
                        met[f"density_{lab}"] = ok.mean()
                        met[f"median_err_px_{lab}"] = np.median(ee[ok]) if ok.any() else np.nan
                    for lo, hi in SLANT_BINS:
                        m = vis & (slant >= lo) & (slant < hi)
                        ee = np.abs(e[m])
                        ok = np.isfinite(ee)
                        if ok.sum() > 100:
                            met[f"median_err_px_slant_{lo}_{hi}"] = np.median(ee[ok])
                    # pixel locking: mean signed error vs fractional part of the true disparity
                    m = vis & np.isfinite(e) & (np.abs(e) < 1.0)
                    frac = dgt[m] - np.floor(dgt[m])
                    bins = np.minimum((frac * 10).astype(int), 9)
                    for b in range(10):
                        sel = bins == b
                        if sel.sum() > 50:
                            met[f"lock_mean_err_bin{b}"] = e[m][sel].mean()
                    # depth error vs prediction sigma_Z = Z^2 sigma_d / (f B), sigma_d robust (MAD)
                    m = vis & np.isfinite(e) & (np.abs(e) < 2.0)
                    sig_d = 1.4826 * np.median(np.abs(e[m] - np.median(e[m])))
                    met["sigma_d_px"] = sig_d
                    zest = pr.disparity_to_depth(d)
                    ez = zest - z
                    for lo, hi in DEPTH_BINS:
                        mm = m & (z >= lo) & (z < hi) & np.isfinite(ez)
                        if mm.sum() > 200:
                            met[f"depth_sigma_m_Z{lo:g}"] = 1.4826 * np.median(np.abs(ez[mm] - np.median(ez[mm])))
                            met[f"depth_pred_m_Z{lo:g}"] = np.median(z[mm]) ** 2 * sig_d / (pr.focal * B)
                    add(rows, base, name, met, grp)
                    if k == 0 and v == s["example"]["view"] and abs(B - s["example"]["baseline_m"]) < 1e-9:
                        ex[name] = d
                if ex:
                    examples["two_view"] = {"left": L, "d_gt": np.where(vis, dgt, np.nan), **{f"d_{n}": d for n, d in ex.items()}}
                print(f"  two_view trial {k} view {v} B {B:g}: done", flush=True)


# --------------------------------------------------------------------------- 3. MVS
def sparse_setup(points, cams_used, p4):
    """Scene centre, scale, ground plane and height range from sparse points."""
    m = p4["mvs"]
    P = points[np.all(np.isfinite(points), axis=1)]
    center = np.median(P, axis=0)
    scale = float(np.median(np.linalg.norm(P - center, axis=1)))
    thr = float(m["plane_threshold_rel"]) * scale
    pl = dominant_planes(P, 1, thr, np.random.default_rng(0), iterations=2000)
    if not pl:
        raise RuntimeError("no dominant plane in the sparse points")
    mean_c = np.mean([c.center for c in cams_used], axis=0)
    g = orient_towards(pl[0], mean_c)
    h = P @ g.normal
    return {"center": center, "scale": scale, "normal": g.normal, "ground_offset": g.offset, "h_min": g.offset - 3 * thr,
            "h_max": float(np.percentile(h, 99.5)) + 3 * thr, "points": P, "ground_inliers": int(g.inliers.sum())}


def families_for(cam, setup, names, p4):
    m = p4["mvs"]
    fam = []
    for n in names:
        if n == "fronto":
            pz = cam.project(setup["points"])
            ok = pz.in_front & cam.intrinsics.in_image(np.where(np.isfinite(pz.uv), pz.uv, -1.0))
            z = pz.depth[ok]
            lo, hi = np.percentile(z, 0.5), np.percentile(z, 99.5)
            mg = float(m["range_margin_rel"])
            fam.append(fronto_family(lo * (1 - mg), hi * (1 + mg), int(m["fronto_planes"])))
        elif n == "ground":
            fam.append(world_plane_family(cam, setup["normal"], setup["h_min"], setup["h_max"],
                                          int(m["ground_planes"]), "ground"))
        else:
            raise ValueError(f"unknown plane family {n!r}")
    return fam


def sweep_view(i, cams, images, setup, spec, p4):
    m = p4["mvs"]
    src = select_sources(cams, i, setup["center"], int(spec.get("sources", 4)))
    sw = m["sweep"]
    dm = plane_sweep(cams[i], images[i], [cams[j] for j in src], [images[j] for j in src],
                     families_for(cams[i], setup, spec["families"], p4), window=int(sw["window"]),
                     aggregation=spec.get("aggregation", "best_k"), k=int(spec.get("k", 2)),
                     regularize=bool(spec.get("regularize", False)), P1=float(spec.get("P1", sw["P1"])),
                     P2=float(spec.get("P2", sw["P2"])), min_std=float(sw["min_std"]), min_zncc=float(sw["min_zncc"]),
                     fill_textureless=bool(spec.get("fill_textureless", False)))
    return dm, src


def mvs_study(cfg, p4, trials, rows, quick, examples):
    m = p4["mvs"]
    variants = list(m["depth_maps"]["variants"].items())
    refs = m["depth_maps"]["ref_views"]
    fz = m["fusion"]
    if quick:
        variants, refs = variants[:3], refs[:2]
    for k in range(trials):
        seed = p4["trial_seed_base"] + k
        c = scene_cfg(cfg, seed)
        cams = cameras(c)
        scene = render_scene(c, cams)
        images = [v.image for v in scene.views]
        gtd = [v.depth for v in scene.views]
        base = {"study": "mvs", "trial": k, "seed": seed}
        # sparse points: SfM (Phase 3 pipeline) or, for tests only, ground-truth surface samples
        t = time.perf_counter()
        rec, sim = None, None
        if m["sparse_points"] == "sfm":
            res = run_image_sfm(images, [cm.intrinsics for cm in cams], stream_rng(seed, "pipeline"),
                                copy.deepcopy(cfg["phase3"]["pipeline"]))
            rec = res.reconstruction
            sim = align_to_ground_truth(rec.R_cw, rec.t_cw, rec.registered, np.stack([cm.center for cm in cams]))
            sparse_gt = sim.apply(rec.points[rec.valid_points])
        elif m["sparse_points"] == "ground_truth_samples":
            allp = observed_surface_samples(cams, gtd, stride=4, min_views=2, voxel=0.02)
            sel = np.random.default_rng(seed).choice(len(allp), min(len(allp), int(m["num_sparse_gt_samples"])),
                                                     replace=False)
            sparse_gt = allp[sel]
        else:
            raise ValueError("mvs.sparse_points must be sfm or ground_truth_samples")
        t_sparse = time.perf_counter() - t
        setup = sparse_setup(sparse_gt, cams, p4)
        up = np.array([0.0, 0.0, 1.0])
        add(rows, base, "setup", {"time_sparse_s": t_sparse, "num_sparse_points": len(sparse_gt),
                                  "ground_normal_error_deg": np.degrees(np.arccos(abs(setup["normal"] @ up))),
                                  "ground_inliers": setup["ground_inliers"],
                                  "ground_height_error_m": abs(setup["ground_offset"] * np.sign(setup["normal"] @ up)
                                                               - c["render"]["scene"]["ground"]["z_m"])})
        # 3a. depth maps of selected reference views, ground-truth poses
        for vname, spec in variants:
            for i in refs:
                dm, _ = sweep_view(i, cams, images, setup, spec, p4)
                met = depth_metrics(dm.depth, gtd[i]) | {"time_s": dm.timings_s["total"]}
                fid = scene.views[i].face_id
                for lab, mk in (("ground", fid == 0), ("boxes", fid > 0)):
                    sub = depth_metrics(dm.depth, gtd[i], mk)
                    met[f"density_{lab}"] = sub["density"]
                    met[f"median_abs_err_m_{lab}"] = sub["median_abs_err_m"]
                add(rows, base, vname, met, f"ref={i}")
                if k == 0 and i == refs[0]:
                    examples.setdefault("mvs", {"image": images[i], "depth_gt": gtd[i]})[f"depth_{vname}"] = dm.depth
            print(f"  mvs trial {k} depth maps {vname}: done", flush=True)
        # 3b. fusion of all views
        gt_samples = observed_surface_samples(cams, gtd, stride=int(fz["gt_samples"]["stride"]),
                                              min_views=int(fz["gt_samples"]["min_views"]),
                                              voxel=float(fz["gt_samples"]["voxel_m"]))
        taus = [t / 1000.0 for t in fz["taus_mm"]]
        spec = dict(m["depth_maps"]["variants"][fz["variant"]])
        poses = fz["poses"] if m["sparse_points"] == "sfm" else ["ground_truth"]
        if rec is not None:
            add(rows, base, "sparse_sfm", cloud_metrics(sparse_gt, scene.faces, gt_samples, taus))
        for pose in poses:
            if pose == "ground_truth":
                cams_p, idx, setup_p = cams, list(range(len(cams))), setup
            else:
                idx = list(np.flatnonzero(rec.registered))
                cams_p = [PinholeCamera(cams[i].intrinsics, rec.R_cw[i], rec.t_cw[i]) for i in idx]
                setup_p = sparse_setup(rec.points[rec.valid_points], cams_p, p4)
            imgs_p = [images[i] for i in idx]
            t = time.perf_counter()
            depths, srcs = [], []
            for j in range(len(cams_p)):
                dm, src = sweep_view(j, cams_p, imgs_p, setup_p, spec, p4)
                depths.append(dm.depth)
                srcs.append(src)
            t_sweep = time.perf_counter() - t
            for mc in fz["min_consistent"]:
                t = time.perf_counter()
                fc = fuse_depth_maps(cams_p, depths, srcs, imgs_p, min_consistent=int(mc),
                                     max_rel_depth=float(fz["max_rel_depth"]), max_reproj_px=float(fz["max_reproj_px"]))
                t_fuse = time.perf_counter() - t
                P = fc.points if pose == "ground_truth" else sim.apply(fc.points)
                Pd, vals = voxel_downsample(P, float(fz["voxel_m"]), fc.intensity)
                met = cloud_metrics(Pd, scene.faces, gt_samples, taus) | {
                    "time_sweep_s": t_sweep, "time_fuse_s": t_fuse, "views": len(cams_p),
                    "points_before_voxel": len(fc.points)}
                add(rows, base, f"fused_{pose}", met, f"min_consistent={mc}")
                if k == 0 and mc == 2:
                    sub, _ = voxel_downsample(Pd, 0.01)
                    examples.setdefault("fusion", {})[pose] = {
                        "points": sub, "dist": point_to_surface_distance(scene.faces, sub)}
            print(f"  mvs trial {k} fusion {pose}: {len(cams_p)} views, sweep {t_sweep:.0f} s", flush=True)


# --------------------------------------------------------------------------- outputs
def summarize(rows):
    from collections import defaultdict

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


def pooled(rows, study, variant, metric, group_prefix=""):
    """Median over all rows (trials and groups) of one metric; used for the across-reference summary."""
    v = [r["value"] for r in rows if r["study"] == study and r["variant"] == variant and r["metric"] == metric
         and r["group"].startswith(group_prefix)]
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else None


def save_examples(examples, out_dir):
    flat = {}
    for key, val in examples.items():
        if key == "fusion":
            for pose, d in val.items():
                flat[f"fusion_{pose}_points"] = d["points"]
                flat[f"fusion_{pose}_dist"] = d["dist"]
        else:
            for k2, arr in val.items():
                flat[f"{key}__{k2}"] = arr
    np.savez_compressed(out_dir / "examples.npz", **flat)


def load_examples(path):
    z = np.load(path)
    ex: dict = {}
    for k in z.files:
        if k.startswith("fusion_"):
            pose, what = k[len("fusion_"):].rsplit("_", 1)  # e.g. ground_truth, points
            ex.setdefault("fusion", {}).setdefault(pose, {})[what] = z[k]
        else:
            a, b = k.split("__", 1)
            ex.setdefault(a, {})[b] = z[k]
    return ex


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--quick", action="store_true", help="1 trial, reduced studies")
    ap.add_argument("--only", choices=["rectification", "two_view", "mvs"], action="append")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    p4 = cfg["phase4"]
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / p4["output_dir"]
    fig_dir = (out_dir / "figures") if args.out_dir else REPO_ROOT / p4["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        from mv3d.visualization.phase4 import make_phase4_figures

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
        ex_path = out_dir / "examples.npz"
        examples = load_examples(ex_path) if ex_path.exists() else {}
        for path in make_phase4_figures(summary, examples, fig_dir):
            print(f"wrote {path}")
        return 0
    studies = args.only or ["rectification", "two_view", "mvs"]
    trials = 1 if args.quick else int(p4["trials"])
    rows: list[dict] = []
    examples: dict = {}
    t0 = time.perf_counter()
    if "rectification" in studies:
        print("[rectification]", flush=True)
        rectification_study(cfg, p4, rows)
    if "two_view" in studies:
        print("[two_view]", flush=True)
        two_view_study(cfg, p4, trials, rows, args.quick, examples)
    if "mvs" in studies:
        print("[mvs]", flush=True)
        mvs_study(cfg, p4, trials, rows, args.quick, examples)
    elapsed = time.perf_counter() - t0
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    # depth-map variants pooled over reference views and trials
    for vname in p4["mvs"]["depth_maps"]["variants"]:
        for metric in ("density", "median_abs_err_m", "within_5mm", "within_20mm", "est_over_50mm", "time_s",
                       "median_abs_err_m_ground", "median_abs_err_m_boxes", "density_ground", "density_boxes"):
            val = pooled(rows, "mvs", vname, metric, "ref=")
            if val is not None:
                summary.append({"study": "mvs", "variant": vname, "metric": metric, "group": "all_refs",
                                "n": None, "median": val, "mean": None, "min": None, "max": None})
    (out_dir / "summary.json").write_text(json.dumps({
        "description": "Phase 4 dense reconstruction experiments on rendered scenes", "config": p4,
        "quick": args.quick, "studies": studies, "elapsed_s": elapsed,
        "system": collect_system_info(REPO_ROOT), "summary": summary}, indent=2), encoding="utf-8")
    if examples:
        save_examples(examples, out_dir)
    if not args.no_figures:
        from mv3d.visualization.phase4 import make_phase4_figures

        for path in make_phase4_figures(summary, examples, fig_dir):
            print(f"wrote {path}")
    print(f"{len(rows)} result rows in {elapsed:.1f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
