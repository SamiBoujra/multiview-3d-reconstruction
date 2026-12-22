"""Interactive camera-geometry experiments (Phase 1 solvers, run for real on every parameter change).

A two-camera rig looks at random points in a box. The user sets focal length, baseline, pixel noise,
outlier fraction and lens distortion; the functions below project the points, corrupt the
observations, and run the project's own solvers:

* triangulation: :func:`mv3d.geometry.triangulation.triangulate` (DLT, with true poses);
* relative pose: :func:`mv3d.geometry.epipolar.estimate_relative_pose` (8-point RANSAC + refinement);
* absolute pose: :func:`mv3d.geometry.pnp.solve_pnp_ransac` (6-point DLT RANSAC + LM).

Everything is deterministic for a given seed. Nothing here is cached: these are live measurements.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from mv3d.camera.distortion import BrownConrady
from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.datasets.synthetic import look_at_rotation
from mv3d.geometry.epipolar import essential_from_pose, estimate_relative_pose, fundamental_from_essential
from mv3d.geometry.pnp import reprojection_errors, solve_pnp_ransac
from mv3d.geometry.rotations import rotation_error_deg
from mv3d.geometry.transforms import relative_pose
from mv3d.geometry.triangulation import triangulate, triangulation_angle_deg

WIDTH, HEIGHT = 640, 480


def make_rig(focal_px: float, baseline_m: float, distance_m: float, k1: float = 0.0, k2: float = 0.0):
    """Two cameras ``baseline_m`` apart on the x axis, both looking at the box centre."""
    K = Intrinsics(focal_px, focal_px, (WIDTH - 1) / 2, (HEIGHT - 1) / 2, WIDTH, HEIGHT)
    dist = None if (k1 == 0 and k2 == 0) else BrownConrady(k1=k1, k2=k2)
    target = np.array([0.0, 0.0, distance_m])
    up = np.array([0.0, -1.0, 0.0])  # world -Y is up: camera frames stay close to the identity
    cams = []
    for cx in (-baseline_m / 2, baseline_m / 2):
        C = np.array([cx, 0.0, 0.0])
        R = look_at_rotation(C, target, up)
        cams.append(PinholeCamera(K, R, -R @ C, dist))
    return cams


def two_view_experiment(focal_px: float = 600.0, baseline_m: float = 0.5, distance_m: float = 4.0,
                        sigma_px: float = 0.5, outlier_fraction: float = 0.1, num_points: int = 300,
                        k1: float = 0.0, k2: float = 0.0, threshold_px: float = 2.0, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cams = make_rig(focal_px, baseline_m, distance_m, k1, k2)
    half = 0.25 * distance_m
    X = rng.uniform([-half, -half, distance_m - half], [half, half, distance_m + half], (num_points * 3, 3))
    pr = [c.project(X) for c in cams]
    vis = np.all([p.in_front & np.all((p.uv >= 0) & (p.uv <= [WIDTH - 1, HEIGHT - 1]), axis=1) for p in pr], axis=0)
    X = X[vis][:num_points]
    uv_true = np.stack([c.project(X).uv for c in cams], axis=1)  # (N, 2, 2)
    uv = uv_true + rng.normal(0.0, sigma_px, uv_true.shape)
    n = X.shape[0]
    is_out = np.zeros(n, bool)
    k = int(round(outlier_fraction * n))
    if k:
        idx = rng.choice(n, k, replace=False)
        is_out[idx] = True
        uv[idx, 1] = rng.uniform([0, 0], [WIDTH - 1, HEIGHT - 1], (k, 2))  # second view replaced
    out: dict[str, Any] = {"cams": cams, "X": X, "uv": uv, "uv_true": uv_true, "is_outlier": is_out,
                           "params": dict(focal_px=focal_px, baseline_m=baseline_m, distance_m=distance_m,
                                          sigma_px=sigma_px, outlier_fraction=outlier_fraction, num_points=n,
                                          k1=k1, k2=k2, threshold_px=threshold_px, seed=seed)}
    # --- triangulation with the true poses (DLT on undistorted, normalised coordinates)
    t = time.perf_counter()
    Xt = triangulate(cams, uv, np.ones((n, 2), bool), "dlt")
    out["time_triangulation_ms"] = 1e3 * (time.perf_counter() - t)
    err = np.linalg.norm(Xt - X, axis=1)
    out["X_tri"] = Xt
    out["tri_err_inliers_m"] = err[~is_out]
    out["tri_rmse_inliers_m"] = float(np.sqrt(np.mean(err[~is_out] ** 2))) if (~is_out).any() else np.nan
    out["tri_angle_deg_median"] = float(np.median(triangulation_angle_deg(np.stack([c.center for c in cams]), X,
                                                                         np.ones((n, 2), bool))))
    rep = []
    for v, c in enumerate(cams):
        p = c.project(Xt).uv
        rep.append(np.linalg.norm(p - uv[:, v], axis=1))
    out["reproj_err_px"] = np.stack(rep, 1)
    # --- relative pose (RANSAC on normalised coordinates; threshold given in pixels)
    xn = [c.normalized(uv[:, v])[0] for v, c in enumerate(cams)]
    t = time.perf_counter()
    est = estimate_relative_pose(xn[0], xn[1], robust=True, threshold=threshold_px / focal_px, rng=rng)
    out["time_relative_pose_ms"] = 1e3 * (time.perf_counter() - t)
    R_gt, t_gt = relative_pose(cams[0].R_cw, cams[0].t_cw, cams[1].R_cw, cams[1].t_cw)
    if est["R"] is not None:
        out["rel_rot_err_deg"] = float(rotation_error_deg(est["R"], R_gt))
        tg = t_gt / np.linalg.norm(t_gt)
        out["rel_trans_dir_err_deg"] = float(np.degrees(np.arccos(np.clip(abs(est["t"] @ tg), -1, 1))))
        inl = est["inliers"]
        out["inliers"] = inl
        out["inlier_precision"] = float((inl & ~is_out).sum() / max(inl.sum(), 1))
        out["inlier_recall"] = float((inl & ~is_out).sum() / max((~is_out).sum(), 1))
        E = essential_from_pose(est["R"], est["t"])
        out["F_est"] = fundamental_from_essential(E, cams[0].intrinsics.K, cams[1].intrinsics.K)
    else:
        out.update(rel_rot_err_deg=np.nan, rel_trans_dir_err_deg=np.nan, inliers=np.zeros(n, bool),
                   inlier_precision=np.nan, inlier_recall=np.nan, F_est=None)
    out["F_gt"] = fundamental_from_essential(essential_from_pose(R_gt, t_gt), cams[0].intrinsics.K,
                                             cams[1].intrinsics.K)
    # --- absolute pose of camera 2 from the true 3D points (PnP RANSAC)
    t = time.perf_counter()
    res = solve_pnp_ransac(cams[1], X, uv[:, 1], threshold_px, rng)
    out["time_pnp_ms"] = 1e3 * (time.perf_counter() - t)
    if res.model is not None:
        R, tt = res.model
        out["pnp_rot_err_deg"] = float(rotation_error_deg(R, cams[1].R_cw))
        out["pnp_center_err_m"] = float(np.linalg.norm(-R.T @ tt - cams[1].center))
        out["pnp_reproj_rms_inliers_px"] = float(np.sqrt(np.mean(
            reprojection_errors(cams[1], R, tt, X[res.inliers], uv[res.inliers, 1]) ** 2)))
    else:
        out.update(pnp_rot_err_deg=np.nan, pnp_center_err_m=np.nan, pnp_reproj_rms_inliers_px=np.nan)
    return out


SWEEPS = {"sigma_px": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0), "outlier_fraction": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
          "baseline_m": (0.05, 0.1, 0.25, 0.5, 1.0, 2.0), "focal_px": (300.0, 450.0, 600.0, 900.0, 1200.0)}
SWEEP_METRICS = ("tri_rmse_inliers_m", "rel_rot_err_deg", "rel_trans_dir_err_deg", "pnp_rot_err_deg",
                 "pnp_center_err_m")


def sweep(param: str, base: dict[str, Any], trials: int = 5, progress=None) -> dict[str, Any]:
    """Run :func:`two_view_experiment` over :data:`SWEEPS[param]` (``trials`` seeds each); medians."""
    values = SWEEPS[param]
    res = {m: [] for m in SWEEP_METRICS}
    for i, v in enumerate(values):
        per = {m: [] for m in SWEEP_METRICS}
        for s in range(trials):
            r = two_view_experiment(**(base | {param: v, "seed": 1000 * i + s}))
            for m in SWEEP_METRICS:
                per[m].append(r[m])
        for m in SWEEP_METRICS:
            res[m].append(float(np.nanmedian(per[m])) if np.isfinite(per[m]).any() else np.nan)
        if progress:
            progress((i + 1) / len(values), f"{param} = {v:g}")
    return {"param": param, "values": list(values), "trials": trials, **res}


def distortion_grid(k1: float, k2: float, focal_px: float = 600.0, n: int = 15) -> dict[str, np.ndarray]:
    """A regular pixel grid, its distorted image (forward model) and the round trip through undistortion."""
    K = Intrinsics(focal_px, focal_px, (WIDTH - 1) / 2, (HEIGHT - 1) / 2, WIDTH, HEIGHT)
    cam = PinholeCamera(K, np.eye(3), np.zeros(3), BrownConrady(k1=k1, k2=k2) if (k1 or k2) else None)
    u, v = np.meshgrid(np.linspace(0, WIDTH - 1, n), np.linspace(0, HEIGHT - 1, n))
    grid = np.stack([u.ravel(), v.ravel()], 1)
    xn = K.pixel_to_normalized(grid)
    X = np.concatenate([xn, np.ones((len(xn), 1))], 1)
    distorted = cam.project(X).uv
    back = K.normalized_to_pixel(cam.normalized(distorted)[0])
    return {"grid": grid, "distorted": distorted, "roundtrip_err_px": np.linalg.norm(back - grid, axis=1), "n": n}
