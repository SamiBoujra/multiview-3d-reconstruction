"""Phase 5 experiments: PatchMatch MVS with per-pixel slanted planes against the Phase 4
plane sweep, on the same rendered scenes (same seeds: paired comparison).

Studies (configuration: ``configs/phase5.yaml``):

1. depth_maps - selected reference views, ground-truth poses: depth accuracy and density
                (all pixels, ground / boxes, textured / textureless reference windows),
                normal accuracy, run time, and the PatchMatch convergence trace;
2. fusion     - all views fused (Phase 4 fusion), plane sweep against PatchMatch, with
                ground-truth poses and with the Phase 3 SfM poses: precision / recall /
                F-score of the cloud;
3. texture    - fine-grained texture added to every surface (``fine_noise_dn``): how much
                of the remaining incompleteness is due to the test images.

Sweep ranges, PatchMatch depth ranges and the ground normal come from the sparse SfM
points, never from ground-truth geometry. The texture study renders the same geometry
with more texture and reuses the scene's SfM setup (the geometry is unchanged).

Usage (repository root):
    python experiments/phase5_patchmatch.py            # full run
    python experiments/phase5_patchmatch.py --quick    # 1 trial, reduced studies
    python experiments/phase5_patchmatch.py --figures-only
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from phase4_dense import FIELDS, add, cameras, families_for, pooled, scene_cfg, sparse_setup, summarize  # noqa: E402

from mv3d.camera.pinhole import PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.rendered import point_to_surface_distance, render_scene  # noqa: E402
from mv3d.evaluation.dense import (cloud_metrics, depth_metrics, ground_truth_normals, normal_metrics,  # noqa: E402
                                   observed_surface_samples)
from mv3d.evaluation.reconstruction import align_to_ground_truth  # noqa: E402
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.mvs.fusion import fuse_depth_maps, voxel_downsample  # noqa: E402
from mv3d.mvs.patchmatch import patchmatch  # noqa: E402
from mv3d.mvs.plane_sweep import plane_sweep  # noqa: E402
from mv3d.mvs.views import select_sources  # noqa: E402
from mv3d.sfm.pipeline import run_image_sfm  # noqa: E402

DEPTH_KEYS = ("density", "median_abs_err_m", "within_2mm", "within_5mm", "within_20mm", "est_over_50mm")


def textureless(img: np.ndarray, window: int = 7, min_std: float = 4.0) -> np.ndarray:
    I = img.astype(np.float32)
    m = cv2.boxFilter(I, cv2.CV_32F, (window, window), borderType=cv2.BORDER_REFLECT)
    v = cv2.boxFilter(I * I, cv2.CV_32F, (window, window), borderType=cv2.BORDER_REFLECT) - m * m
    return v < min_std * min_std


def depth_range(cam: PinholeCamera, setup: dict, p4: dict) -> tuple[float, float]:
    """Same range as the Phase 4 fronto family: sparse-point depth percentiles -/+ margin."""
    fam = families_for(cam, setup, ["fronto"], p4)[0]
    return float(1.0 / fam.values.max()), float(1.0 / fam.values.min())


# --------------------------------------------------------------------------- one depth map
def run_sweep(i, cams, images, setup, p4, p5):
    spec = p4["mvs"]["depth_maps"]["variants"][p5["sweep_variant"]]
    sw = p4["mvs"]["sweep"]
    src = select_sources(cams, i, setup["center"], int(spec.get("sources", 4)))
    fams = families_for(cams[i], setup, spec["families"], p4)
    dm = plane_sweep(cams[i], images[i], [cams[j] for j in src], [images[j] for j in src], fams,
                     window=int(sw["window"]), aggregation=spec.get("aggregation", "best_k"), k=int(spec.get("k", 2)),
                     min_std=float(sw["min_std"]), min_zncc=float(sw["min_zncc"]))
    normal = np.full(dm.depth.shape + (3,), np.nan)
    for fi, f in enumerate(fams):
        normal[dm.family == fi] = f.normal
    K = cams[i].intrinsics
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    rays = np.stack([uu, vv, np.ones_like(uu)], -1) @ K.K_inv.T
    normal *= -np.sign(np.sum(normal * rays, axis=-1, keepdims=True))  # same plane, facing the camera
    normal[~np.isfinite(dm.depth)] = np.nan
    return dm.depth, normal, dm.timings_s["total"], src


def run_depth(method, i, cams, images, setup, p4, p5, seed, callback=None, sweep_result=None):
    """(depth, normal, time_s, sources, extra) of ``method`` for reference view ``i``."""
    if method == "sweep":
        d, n, t, src = run_sweep(i, cams, images, setup, p4, p5)
        return d, n, t, src, {}
    spec = dict(p5["patchmatch"]) | dict(p5["depth_maps"]["methods"].get(method, {}))
    init, t_init = None, 0.0
    if spec.pop("init", None) == "sweep":
        if sweep_result is None:
            sweep_result = run_sweep(i, cams, images, setup, p4, p5)
        init, t_init = (sweep_result[0], sweep_result[1]), sweep_result[2]
    src = select_sources(cams, i, setup["center"], int(spec.pop("sources")))
    z0, z1 = depth_range(cams[i], setup, p4)
    r = patchmatch(cams[i], images[i], [cams[j] for j in src], [images[j] for j in src], z0, z1,
                   iterations=int(spec["iterations"]), window=int(spec["window"]), stride=int(spec["stride"]),
                   k=int(spec["k"]), bilateral=bool(spec["bilateral"]), sigma_color=float(spec["sigma_color"]),
                   far=int(spec["far"]), max_normal_deg=float(spec["max_normal_deg"]), min_std=float(spec["min_std"]),
                   min_zncc=float(spec["min_zncc"]), init=init, seed=int(stream_rng(seed, f"pm{i}").integers(2**31)),
                   callback=callback)
    n = r.normal.copy()
    n[~np.isfinite(r.depth)] = np.nan
    return r.depth, n, r.timings_s["total"] + t_init, src, {"time_init_s": t_init, "history": r.history}


def depth_map_metrics(d, n, gt_d, gt_n, fid, tl):
    met = {k: v for k, v in depth_metrics(d, gt_d).items() if k in DEPTH_KEYS}
    for lab, mk in (("ground", fid == 0), ("boxes", fid > 0), ("textured", ~tl), ("textureless", tl)):
        sub = depth_metrics(d, gt_d, mk)
        for k in ("density", "median_abs_err_m", "within_5mm", "est_over_50mm"):
            met[f"{k}_{lab}"] = sub[k]
    met |= normal_metrics(n, gt_n, np.isfinite(d))
    bg = fid < 0
    met["background_estimates"] = float(np.isfinite(d)[bg].mean()) if bg.any() else 0.0  # pixels with no surface
    return met


# --------------------------------------------------------------------------- per-scene preparation
def prepare(cfg, p4, seed, fine_noise=None):
    c = scene_cfg(cfg, seed)
    if fine_noise is not None:
        c["render"]["scene"]["fine_noise_dn"] = float(fine_noise)
    cams = cameras(c)
    scene = render_scene(c, cams)
    return c, cams, scene


def sfm_setup(cfg, p4, cams, scene, seed):
    images = [v.image for v in scene.views]
    t = time.perf_counter()
    res = run_image_sfm(images, [cm.intrinsics for cm in cams], stream_rng(seed, "pipeline"),
                        copy.deepcopy(cfg["phase3"]["pipeline"]))
    rec = res.reconstruction
    sim = align_to_ground_truth(rec.R_cw, rec.t_cw, rec.registered, np.stack([cm.center for cm in cams]))
    sparse = sim.apply(rec.points[rec.valid_points])
    return rec, sim, sparse, time.perf_counter() - t


def ground_truth_samples_setup(p4, cams, scene, seed):
    """For tests only: sparse points sampled from the true surface instead of SfM."""
    allp = observed_surface_samples(cams, [v.depth for v in scene.views], stride=4, min_views=2, voxel=0.02)
    sel = np.random.default_rng(seed).choice(len(allp), min(len(allp), int(p4["mvs"]["num_sparse_gt_samples"])),
                                             replace=False)
    return allp[sel]


# --------------------------------------------------------------------------- studies
def depth_map_study(k, seed, p4, p5, cams, scene, setup, rows, examples, quick, refs=None):
    s = p5["depth_maps"]
    refs = refs or s["ref_views"][: (2 if quick else None)]
    methods = list(s["methods"])
    trace_its = set(int(x) for x in s["trace_iterations"])
    images = [v.image for v in scene.views]
    base = {"study": "depth_maps", "trial": k, "seed": seed}
    for i in refs:
        v = scene.views[i]
        gt_n = ground_truth_normals(scene.faces, cams[i], v.face_id)
        tl = textureless(v.image, 7, float(s["textureless_std"])) & (v.face_id >= 0)
        add(rows, base, "scene", {"textureless_fraction": tl[v.face_id >= 0].mean()}, f"ref={i}")
        sweep_res = None
        for m in methods:
            trace = []

            def cb(it, d, n, cost, trace=trace):
                if it in trace_its:
                    dd = np.where(1.0 - cost >= float(p5["patchmatch"]["min_zncc"]), d, np.nan)
                    trace.append((it, depth_metrics(dd, v.depth)))

            d, n, t, _, extra = run_depth(m, i, cams, images, setup, p4, p5, seed, cb, sweep_res)
            if m == "sweep":
                sweep_res = (d, n, t, None)
            met = depth_map_metrics(d, n, v.depth, gt_n, v.face_id, tl) | {"time_s": t}
            if "time_init_s" in extra and extra["time_init_s"]:
                met["time_init_s"] = extra["time_init_s"]
            add(rows, base, m, met, f"ref={i}")
            for it, tm in trace:
                add(rows, base, f"{m}_trace", {key: tm[key] for key in ("within_5mm", "median_abs_err_m", "density")},
                    f"it={it}")
            if k == 0 and i == refs[0]:  # example: scene 0, first reference view
                ex = examples.setdefault("depth", {"image": v.image, "depth_gt": v.depth, "normal_gt": gt_n,
                                                   "textureless": tl})
                ex[f"depth_{m}"] = d
                ex[f"normal_{m}"] = n
            print(f"  depth_maps trial {k} ref {i} {m}: {t:.0f} s, within 5 mm {met['within_5mm']:.3f}", flush=True)


def fusion_study(k, seed, cfg, p4, p5, cams, scene, setup, rec, sim, rows, examples, quick):
    fz = p4["mvs"]["fusion"]
    f5 = p5["fusion"]
    images = [v.image for v in scene.views]
    gtd = [v.depth for v in scene.views]
    gt_samples = observed_surface_samples(cams, gtd, stride=int(fz["gt_samples"]["stride"]),
                                          min_views=int(fz["gt_samples"]["min_views"]),
                                          voxel=float(fz["gt_samples"]["voxel_m"]))
    taus = [t / 1000.0 for t in fz["taus_mm"]]
    base = {"study": "fusion", "trial": k, "seed": seed}
    for method, pose in f5["runs"][: (2 if quick else None)]:
        if pose == "ground_truth":
            cams_p, idx, setup_p = cams, list(range(len(cams))), setup
        elif rec is not None:
            idx = list(np.flatnonzero(rec.registered))
            cams_p = [PinholeCamera(cams[i].intrinsics, rec.R_cw[i], rec.t_cw[i]) for i in idx]
            setup_p = sparse_setup(rec.points[rec.valid_points], cams_p, p4)
        else:
            continue
        imgs_p = [images[i] for i in idx]
        t = time.perf_counter()
        depths, srcs = [], []
        for j in range(len(cams_p)):
            d, _, _, src, _ = run_depth(method, j, cams_p, imgs_p, setup_p, p4, p5, seed + 1000 * (pose == "sfm"))
            depths.append(d)
            srcs.append(src)
        t_depth = time.perf_counter() - t
        for mc in f5["min_consistent"]:
            t = time.perf_counter()
            fc = fuse_depth_maps(cams_p, depths, srcs, imgs_p, min_consistent=int(mc),
                                 max_rel_depth=float(fz["max_rel_depth"]), max_reproj_px=float(fz["max_reproj_px"]))
            t_fuse = time.perf_counter() - t
            P = fc.points if pose == "ground_truth" else sim.apply(fc.points)
            Pd, _ = voxel_downsample(P, float(fz["voxel_m"]))
            met = cloud_metrics(Pd, scene.faces, gt_samples, taus) | {
                "time_depth_maps_s": t_depth, "time_fuse_s": t_fuse, "views": len(cams_p)}
            add(rows, base, f"{method}_{pose}", met, f"min_consistent={mc}")
            if mc == 2 and f"{method}_{pose}" not in examples.get("fusion", {}):  # first scene run
                sub, _ = voxel_downsample(Pd, 0.01)
                examples.setdefault("fusion", {})[f"{method}_{pose}"] = {
                    "points": sub, "dist": point_to_surface_distance(scene.faces, sub), "trial": np.array(k)}
        print(f"  fusion trial {k} {method} {pose}: {len(cams_p)} views, depth maps {t_depth:.0f} s", flush=True)


def texture_study(k, seed, cfg, p4, p5, setup, rows, quick):
    s = p5["texture"]
    levels = s["fine_noise_dn"][: (2 if quick else None)]
    base = {"study": "texture", "trial": k, "seed": seed}
    for lvl in levels:
        _, cams, scene = prepare(cfg, p4, seed, lvl)
        images = [v.image for v in scene.views]
        for i in s["ref_views"][: (1 if quick else None)]:
            v = scene.views[i]
            gt_n = ground_truth_normals(scene.faces, cams[i], v.face_id)
            tl = textureless(v.image, 7, float(p5["depth_maps"]["textureless_std"])) & (v.face_id >= 0)
            add(rows, base, "scene", {"textureless_fraction": tl[v.face_id >= 0].mean()}, f"noise={lvl:g}")
            for m in s["methods"]:
                d, n, t, _, _ = run_depth(m, i, cams, images, setup, p4, p5, seed)
                add(rows, base, m, depth_map_metrics(d, n, v.depth, gt_n, v.face_id, tl) | {"time_s": t},
                    f"noise={lvl:g}")
            print(f"  texture trial {k} noise {lvl:g} ref {i}: done", flush=True)


# --------------------------------------------------------------------------- outputs
def read_rows(out_dir):
    with (out_dir / "results.csv").open(newline="", encoding="utf-8") as f:
        return [r | {"value": float(r["value"]), "trial": int(r["trial"]), "seed": int(r["seed"])}
                for r in csv.DictReader(f)]


def write_rows(rows, out_dir):
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def save_examples(examples, out_dir):
    flat = {}
    for key, val in examples.items():
        for k2, arr in val.items():
            if isinstance(arr, dict):
                for k3, a in arr.items():
                    flat[f"{key}__{k2}__{k3}"] = a
            else:
                flat[f"{key}__{k2}"] = arr
    np.savez_compressed(out_dir / "examples.npz", **flat)


def load_examples(path):
    z = np.load(path)
    ex: dict = {}
    for k in z.files:
        parts = k.split("__")
        d = ex.setdefault(parts[0], {})
        if len(parts) == 3:
            d.setdefault(parts[1], {})[parts[2]] = z[k]
        else:
            d[parts[1]] = z[k]
    return ex


def finalize_summary(rows, p5):
    summary = summarize(rows)
    for m in list(p5["depth_maps"]["methods"]) + ["scene"]:
        for metric in sorted({r["metric"] for r in rows if r["study"] == "depth_maps" and r["variant"] == m}):
            val = pooled(rows, "depth_maps", m, metric, "ref=")
            if val is not None:
                summary.append({"study": "depth_maps", "variant": m, "metric": metric, "group": "all_refs",
                                "n": None, "median": val, "mean": None, "min": None, "max": None})
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase5.yaml")
    ap.add_argument("--quick", action="store_true", help="1 trial, reduced studies")
    ap.add_argument("--only", choices=["depth_maps", "fusion", "texture"], action="append")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--trials", type=int, default=None, help="number of scenes (default: config)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows of an interrupted run (results.csv) and run only the missing studies")
    args = ap.parse_args(argv)
    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    p4, p5 = cfg["phase4"], cfg["phase5"]
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / p5["output_dir"]
    fig_dir = (out_dir / "figures") if args.out_dir else REPO_ROOT / p5["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    def figures(summary, examples):
        from mv3d.visualization.phase5 import make_phase5_figures

        for path in make_phase5_figures(summary, examples, fig_dir):
            print(f"wrote {path}")

    if args.figures_only:
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
        ex_path = out_dir / "examples.npz"
        figures(summary, load_examples(ex_path) if ex_path.exists() else {})
        return 0
    studies = args.only or ["depth_maps", "fusion", "texture"]
    trials = 1 if args.quick else (args.trials or int(p5["trials"]))
    rows: list[dict] = []
    if args.resume and (out_dir / "results.csv").exists():
        rows = [r for r in read_rows(out_dir) if r["trial"] < trials]
        # a study counts as done for a trial only if its rows were written, i.e. it completed
        print(f"resuming: {len(rows)} rows kept", flush=True)
    examples: dict = {}
    t0 = time.perf_counter()

    def done(study, k):
        return any(r["study"] == study and r["trial"] == k for r in rows)

    for k in range(trials):
        seed = int(p5["trial_seed_base"]) + k
        todo = [s for s in studies if not done(s, k)]
        need_example = k == 0 and "depth_maps" in studies and "depth_maps" not in todo
        if not todo and not need_example:
            print(f"[trial {k}, seed {seed}] already done", flush=True)
            continue
        print(f"[trial {k}, seed {seed}] running {todo or ['depth example only']}", flush=True)
        _, cams, scene = prepare(cfg, p4, seed)
        rec = sim = None
        t = time.perf_counter()
        if p4["mvs"]["sparse_points"] == "sfm":
            rec, sim, sparse, _ = sfm_setup(cfg, p4, cams, scene, seed)
        else:
            sparse = ground_truth_samples_setup(p4, cams, scene, seed)
        setup = sparse_setup(sparse, cams, p4)
        if not done("setup", k):
            add(rows, {"study": "setup", "trial": k, "seed": seed}, "sparse",
                {"time_s": time.perf_counter() - t, "num_points": len(sparse)})
        if need_example:  # depth maps of this scene were kept: recompute only the (deterministic) example
            depth_map_study(k, seed, p4, p5, cams, scene, setup, [], examples, args.quick,
                            refs=p5["depth_maps"]["ref_views"][:1])
        if "depth_maps" in todo:
            depth_map_study(k, seed, p4, p5, cams, scene, setup, rows, examples, args.quick)
            write_rows(rows, out_dir)
        if "fusion" in todo:
            fusion_study(k, seed, cfg, p4, p5, cams, scene, setup, rec, sim, rows, examples, args.quick)
            write_rows(rows, out_dir)
        if "texture" in todo:
            texture_study(k, seed, cfg, p4, p5, setup, rows, args.quick)
            write_rows(rows, out_dir)
    elapsed = time.perf_counter() - t0
    write_rows(rows, out_dir)
    summary = finalize_summary(rows, p5)
    (out_dir / "summary.json").write_text(json.dumps({
        "description": "Phase 5 PatchMatch MVS experiments on rendered scenes", "config": p5, "quick": args.quick,
        "studies": studies, "trials": trials, "resumed": args.resume, "elapsed_s": elapsed, "system": collect_system_info(REPO_ROOT), "summary": summary},
        indent=2), encoding="utf-8")
    if examples:
        save_examples(examples, out_dir)
    if not args.no_figures:
        figures(summary, examples)
    print(f"{len(rows)} result rows in {elapsed:.1f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
