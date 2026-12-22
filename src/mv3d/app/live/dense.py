"""Live dense reconstruction: two-view depth maps fused over views (Phase 6 pipeline, Phase 4 fusion).

The steps are those of ``experiments/phase6_reconstruction.py`` (stereo partner selection,
rectification, disparity range from the sparse points, depth reprojection, multi-view consistency
fusion, cloud metrics against the exact surfaces); the functions are imported from that script.
With ``views`` the reconstruction uses only a subset of the 32 cameras, which is faster but **not**
the configuration of the saved results; the GUI labels such runs accordingly.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np

from .common import REPO_ROOT, device_label, experiments_on_path, torch_status


def dense_job(params: dict[str, Any], progress=None) -> dict[str, Any]:
    experiments_on_path()
    from phase4_dense import sparse_setup
    from phase6_reconstruction import disparity_range, partner, stereo_depth
    from phase6_stereo import CLASSICAL, load_model
    from scipy.spatial import cKDTree

    from mv3d.camera.pinhole import PinholeCamera
    from mv3d.core.config import load_config
    from mv3d.datasets.rendered import point_to_surface_distance
    from mv3d.evaluation.dense import cloud_metrics, observed_surface_samples
    from mv3d.mvs.fusion import fuse_depth_maps, voxel_downsample
    from mv3d.mvs.views import select_sources
    from mv3d.stereo.rectify import rectify_images

    from .sfm import render_scene, scene_sfm

    seed, method, pose = int(params["seed"]), params["method"], params.get("pose", "ground_truth")
    mc = int(params.get("min_consistent", 2))
    cfg, cams, scene = render_scene(seed)
    p4, rc = cfg["phase4"], cfg["phase6"]["reconstruction"]
    fz = p4["mvs"]["fusion"]
    images = [v.image for v in scene.views]
    if progress:
        progress(0.03, "SfM (sparse points for the disparity range)")
    sf = scene_sfm(seed, scene_bundle=(cfg, cams, scene))
    if pose == "ground_truth":
        idx = list(range(len(cams)))
        cams_p = cams
    else:
        idx = list(np.flatnonzero(sf["registered"]))
        cams_p = [PinholeCamera(cams[i].intrinsics, sf["R_sfm"][i], sf["t_sfm"][i]) for i in idx]
    if params.get("views"):
        keep = [k for k, i in enumerate(idx) if i in set(params["views"])]
        idx, cams_p = [idx[k] for k in keep], [cams_p[k] for k in keep]
    setup = sparse_setup(sf["points"], cams_p, p4)  # points are already in the true frame (Sim(3) applied)
    imgs_p = [images[i] for i in idx]
    srcs = [select_sources(cams_p, i, setup["center"], 4) for i in range(len(cams_p))]
    few = [idx[k] for k, s in enumerate(srcs) if len(s) < mc]
    if few:  # e.g. every 4th camera: neighbours are 90 deg apart, outside select_sources' 3-60 deg window
        raise ValueError(f"views {few} have fewer than min_consistent={mc} fusion neighbours within 3-60 deg; "
                         "choose a denser view subset")
    dev = torch_status()["device"] if method not in CLASSICAL else "cpu"
    pred = None
    if method not in CLASSICAL:
        pred = load_model(method, load_config(REPO_ROOT / "configs" / "neural_stereo.yaml"), dev)
    depths, dm, t_disp = [], defaultdict(list), 0.0
    t0 = time.perf_counter()
    for k in range(len(cams_p)):
        if progress:
            progress(0.15 + 0.7 * k / len(cams_p), f"depth map {k + 1}/{len(cams_p)} ({method})")
        j, pr = partner(cams_p, k, setup["center"], int(rc["partner_candidates"]))
        if pr is None:
            depths.append(np.full(images[0].shape, np.nan))
            continue
        L, R, vl, _ = rectify_images(pr, imgs_p[k], imgs_p[j])
        d_lo, d_hi = disparity_range(pr, setup["points"], int(rc["range_margin_px"]))
        zr, t = stereo_depth(method, pred, pr, L, R, vl, d_lo, d_hi)
        t_disp += t
        from mv3d.stereo.reproject import rectified_depth_to_view

        z = rectified_depth_to_view(pr, zr, cams_p[k])
        depths.append(z)
        g = scene.views[idx[k]].depth
        surf = np.isfinite(g)
        e = np.abs(z - g)[surf]
        ok = np.isfinite(e)
        dm["coverage"].append(float(ok.mean()))
        dm["median_err_mm"].append(1e3 * float(np.median(e[ok])) if ok.any() else np.nan)
    t_depth = time.perf_counter() - t0
    if progress:
        progress(0.88, "fusion")
    t1 = time.perf_counter()
    fc = fuse_depth_maps(cams_p, depths, srcs, imgs_p, min_consistent=mc, max_rel_depth=float(fz["max_rel_depth"]),
                         max_reproj_px=float(fz["max_reproj_px"]))
    t_fuse = time.perf_counter() - t1
    Pd, _ = voxel_downsample(fc.points, float(fz["voxel_m"]))
    gt = observed_surface_samples([cams[i] for i in idx], [scene.views[i].depth for i in idx],
                                  stride=int(fz["gt_samples"]["stride"]), min_views=int(fz["gt_samples"]["min_views"]),
                                  voxel=float(fz["gt_samples"]["voxel_m"]))
    met = cloud_metrics(Pd, scene.faces, gt, [t / 1000.0 for t in fz["taus_mm"]])
    if len(Pd):
        da = point_to_surface_distance(scene.faces, Pd)
        dc, _ = cKDTree(Pd).query(gt, k=1)
        met |= {"chamfer_m": float(da.mean() + dc.mean()), "accuracy_mean_m": float(da.mean()),
                "completeness_mean_m": float(dc.mean())}
    sub, _ = voxel_downsample(Pd, 0.01)
    if progress:
        progress(0.97, "colouring")
    from .scene import grey_values

    return {"seed": seed, "method": method, "pose": pose, "views": idx, "min_consistent": mc,
            "metrics": {k: float(v) for k, v in met.items()},
            "depth_map_median": {k: float(np.nanmedian(v)) for k, v in dm.items()},
            "points": sub.astype(np.float32), "dist": point_to_surface_distance(scene.faces, sub).astype(np.float32),
            "grey": grey_values(sub, cams, images, [v.depth for v in scene.views]),
            "time_depth_maps_s": t_depth, "time_disparity_s": t_disp, "time_fuse_s": t_fuse,
            "hardware": device_label(dev), "all_views": len(idx) == len(cams)}
