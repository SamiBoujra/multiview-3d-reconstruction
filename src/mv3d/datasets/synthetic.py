"""Deterministic synthetic multi-view dataset generator.

The generator produces ground-truth 3D points, cameras on a circular orbit
looking at a common target, and the 2D observations of every point that is
*geometrically* visible in every camera.

Visibility model
----------------
A point is observed by a camera iff (a) its camera-space depth satisfies
``Z_c > min_depth_m`` and (b) its noise-free projection lies in
``[0, width-1] x [0, height-1]``. This is **geometric visibility only**: no
occlusion between points or by surfaces is modelled (points are infinitesimal
and the scene is transparent). Real images would hide some of these points.

Randomness
----------
All draws use named streams derived from the single configured seed
(:func:`mv3d.core.rng.stream_rng`): ``points``, ``noise``, ``dropout``,
``outliers``. Changing the noise settings therefore never changes the 3D
points or the cameras.

Projection
----------
:func:`_reference_project` is a deliberately minimal, private pinhole
projection used **only** to generate test data. The production camera model
belongs to Phase 1 (``mv3d.camera``) and will be validated independently
against these datasets.
"""

from __future__ import annotations

import platform
from typing import Any, Mapping

import numpy as np

from mv3d import __version__
from mv3d.core.config import config_hash
from mv3d.core.rng import stream_rng
from mv3d.datasets.schema import (
    CONVENTIONS,
    SCHEMA_VERSION,
    Camera,
    MultiViewDataset,
    Observations,
    rotation_errors,
    validate_dataset,
)

_ROT_TOL = 1e-12


# --------------------------------------------------------------------------- #
# Camera poses
# --------------------------------------------------------------------------- #
def look_at_rotation(center_w: np.ndarray, target_w: np.ndarray, up_w: np.ndarray) -> np.ndarray:
    """World-to-camera rotation for a camera at ``center_w`` looking at ``target_w``.

    Look-at convention (camera frame X right, Y down, Z forward):

    * ``z_c = normalize(target - center)``         (optical axis)
    * ``x_c = normalize(cross(z_c, up_w))``         (image right)
    * ``y_c = cross(z_c, x_c)``                     (image down)

    The rows of ``R_cw`` are ``x_c, y_c, z_c`` expressed in world coordinates,
    so ``R_cw @ (X_w - C_w)`` gives camera coordinates. With ``up_w = +Z`` the
    world "up" direction projects to the *top* of the image (negative v), i.e.
    images are upright. ``det(R_cw) = +1`` because ``x_c x y_c = z_c``.

    Raises ``ValueError`` when the viewing direction is (anti)parallel to
    ``up_w`` (the roll angle is then undefined).
    """
    c = np.asarray(center_w, dtype=np.float64)
    t = np.asarray(target_w, dtype=np.float64)
    up = np.asarray(up_w, dtype=np.float64)
    forward = t - c
    norm_f = np.linalg.norm(forward)
    if norm_f < 1e-12:
        raise ValueError("camera centre coincides with the look-at target")
    z = forward / norm_f
    x = np.cross(z, up)
    norm_x = np.linalg.norm(x)
    if norm_x < 1e-9 * np.linalg.norm(up):
        raise ValueError("viewing direction is parallel to the up vector; look-at is undefined")
    x /= norm_x
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    orth, det = rotation_errors(R)
    if orth > _ROT_TOL or det > _ROT_TOL:  # pragma: no cover - numerical safeguard
        raise AssertionError(f"look-at produced a non-rotation (orth={orth:.2e}, det={det:.2e})")
    return R


def _orbit_plane_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal (e1, e2) spanning the plane orthogonal to ``up``.

    For ``up = +Z`` this returns ``(+X, +Y)``, so orbit angle 0 lies on +X and
    angles increase counter-clockwise when viewed from above.
    """
    u = up / np.linalg.norm(up)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return e1, e2


def circular_orbit_centers(num_cameras: int, radius_m: float, height_m: float,
                           target_w: np.ndarray, up_w: np.ndarray,
                           start_angle_deg: float = 0.0) -> np.ndarray:
    """Camera centres evenly spaced on a horizontal circle around the target.

    ``C_i = target + radius (cos a_i e1 + sin a_i e2) + height * up_hat`` with
    ``a_i = start + 2 pi i / n``. ``radius_m`` is the horizontal radius; the
    camera-to-target distance is ``sqrt(radius^2 + height^2)``.
    """
    if num_cameras < 1:
        raise ValueError("num_cameras must be >= 1")
    if radius_m <= 0:
        raise ValueError("radius_m must be > 0")
    up = np.asarray(up_w, dtype=np.float64)
    up_hat = up / np.linalg.norm(up)
    e1, e2 = _orbit_plane_basis(up_hat)
    a = np.deg2rad(start_angle_deg) + 2.0 * np.pi * np.arange(num_cameras) / num_cameras
    target = np.asarray(target_w, dtype=np.float64)
    return (target[None, :]
            + radius_m * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
            + height_m * up_hat[None, :])


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #
def sample_points(scene: Mapping[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Sample ``scene['num_points']`` world points (metres) for the scene type.

    * ``volume_box``: uniform in an axis-aligned box ``center +/- half_extent_m``.
    * ``volume_ball``: uniform in a solid ball of ``radius_m``.
    * ``plane``: uniform in a square of half side ``plane.half_size_m`` lying in
      the plane through ``center_m`` with normal ``plane.normal``.
    """
    n = int(scene["num_points"])
    if n < 1:
        raise ValueError("num_points must be >= 1")
    center = np.asarray(scene["center_m"], dtype=np.float64)
    kind = scene["type"]
    if kind == "volume_box":
        h = np.asarray(scene["half_extent_m"], dtype=np.float64)
        return center + rng.uniform(-1.0, 1.0, size=(n, 3)) * h
    if kind == "volume_ball":
        r = float(scene["radius_m"])
        d = rng.standard_normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rad = r * np.cbrt(rng.uniform(0.0, 1.0, size=n))
        return center + d * rad[:, None]
    if kind == "plane":
        normal = np.asarray(scene["plane"]["normal"], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        e1, e2 = _orbit_plane_basis(normal)
        s = float(scene["plane"]["half_size_m"])
        ab = rng.uniform(-s, s, size=(n, 2))
        return center + ab[:, :1] * e1 + ab[:, 1:] * e2
    raise ValueError(f"unknown scene type {kind!r} (volume_box | volume_ball | plane)")


# --------------------------------------------------------------------------- #
# Private reference projection (data generation only; NOT the Phase 1 model)
# --------------------------------------------------------------------------- #
def _reference_project(cam: Camera, X_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points; returns ``(uv (N,2), depth (N,))``.

    ``uv`` is NaN where ``depth <= 0`` (projection undefined/behind camera).
    """
    X_c = X_w @ cam.R_cw.T + cam.t_cw[None, :]
    z = X_c[:, 2]
    uv = np.full((X_w.shape[0], 2), np.nan)
    ok = z > 0
    uv[ok, 0] = cam.fx * X_c[ok, 0] / z[ok] + cam.cx
    uv[ok, 1] = cam.fy * X_c[ok, 1] / z[ok] + cam.cy
    return uv, z


def _in_image(uv: np.ndarray, width: int, height: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return ((uv[:, 0] >= 0.0) & (uv[:, 0] <= width - 1)
                & (uv[:, 1] >= 0.0) & (uv[:, 1] <= height - 1))


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
def build_cameras(cfg: Mapping[str, Any]) -> list[Camera]:
    """Cameras for ``trajectory.type``:

    * ``circular_orbit``: one ring of ``num_cameras`` at ``height_m``.
    * ``multi_ring``: several rings sharing ``radius_m``; ``rings`` is a list of
      ``[num_cameras, height_m, start_angle_deg]``. Camera ids run ring by ring.
      ``num_cameras``/``height_m``/``start_angle_deg`` are ignored.
    """
    cam_cfg, traj = cfg["camera"], cfg["trajectory"]
    K = np.array([[cam_cfg["fx"], 0.0, cam_cfg["cx"]],
                  [0.0, cam_cfg["fy"], cam_cfg["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    target = np.asarray(traj["target_m"], dtype=np.float64)
    up = np.asarray(traj["world_up"], dtype=np.float64)
    if traj["type"] == "circular_orbit":
        centers = circular_orbit_centers(int(traj["num_cameras"]), float(traj["radius_m"]),
                                         float(traj["height_m"]), target, up,
                                         float(traj.get("start_angle_deg", 0.0)))
    elif traj["type"] == "multi_ring":
        rings = traj.get("rings") or []
        if not rings:
            raise ValueError("multi_ring trajectory needs a non-empty 'rings' list")
        centers = np.vstack([circular_orbit_centers(int(n), float(traj["radius_m"]), float(h), target, up, float(a))
                             for n, h, a in rings])
    else:
        raise ValueError(f"unknown trajectory type {traj['type']!r} (circular_orbit | multi_ring)")
    cams = []
    for i, C in enumerate(centers):
        R = look_at_rotation(C, target, up)
        cams.append(Camera(camera_id=i, width=int(cam_cfg["width"]), height=int(cam_cfg["height"]),
                           K=K.copy(), R_cw=R, t_cw=-R @ C))
    return cams


def generate_synthetic_dataset(cfg: Mapping[str, Any]) -> MultiViewDataset:
    """Generate a dataset from a full config (needs top-level ``seed`` and ``dataset``)."""
    seed = int(cfg["seed"])
    dcfg = cfg["dataset"]

    cameras = build_cameras(dcfg)
    points = sample_points(dcfg["scene"], stream_rng(seed, "points"))
    N, C = points.shape[0], len(cameras)
    point_ids = np.arange(N, dtype=np.int64)

    min_depth = float(dcfg["visibility"]["min_depth_m"])
    if min_depth < 0:
        raise ValueError("min_depth_m must be >= 0")
    uv_dense = np.empty((C, N, 2))
    depth_dense = np.empty((C, N))
    geo_vis = np.zeros((C, N), dtype=bool)
    for i, cam in enumerate(cameras):
        uv, z = _reference_project(cam, points)
        uv_dense[i], depth_dense[i] = uv, z
        geo_vis[i] = (z > min_depth) & _in_image(uv, cam.width, cam.height)

    # Dropout: a full (C, N) draw keeps the stream independent of visibility.
    p_drop = float(dcfg["dropout"]["probability"])
    if not 0.0 <= p_drop < 1.0:
        raise ValueError("dropout.probability must be in [0, 1)")
    dropped = (stream_rng(seed, "dropout").random((C, N)) < p_drop) if p_drop > 0 else np.zeros((C, N), bool)
    vis = geo_vis & ~dropped

    rows, cols = np.nonzero(vis)  # row-major => sorted by (camera, point)
    uv_gt = uv_dense[rows, cols]
    uv_meas = uv_gt.copy()

    sigma = float(dcfg["noise"]["sigma_px"])
    if sigma < 0:
        raise ValueError("noise.sigma_px must be >= 0")
    if sigma > 0:
        noise = stream_rng(seed, "noise").normal(0.0, sigma, size=(C, N, 2))
        uv_meas += noise[rows, cols]

    is_outlier = np.zeros(rows.shape[0], dtype=bool)
    frac = float(dcfg["outliers"]["fraction"])
    if not 0.0 <= frac < 1.0:
        raise ValueError("outliers.fraction must be in [0, 1)")
    n_out = int(round(frac * rows.shape[0]))
    if n_out > 0:
        rng_o = stream_rng(seed, "outliers")
        min_err = float(dcfg["outliers"]["min_error_px"])
        idx = np.sort(rng_o.choice(rows.shape[0], size=n_out, replace=False))
        for k in idx:
            W, H = cameras[rows[k]].width, cameras[rows[k]].height
            # Uniform in-image position, re-drawn until it is clearly wrong.
            for _ in range(1000):
                cand = rng_o.uniform([0.0, 0.0], [W - 1.0, H - 1.0])
                if np.linalg.norm(cand - uv_gt[k]) >= min_err:
                    break
            else:  # pragma: no cover
                raise RuntimeError("could not place an outlier; min_error_px too large")
            uv_meas[k] = cand
        is_outlier[idx] = True

    obs = Observations(
        camera_ids=np.array([c.camera_id for c in cameras], dtype=np.int32)[rows],
        point_ids=point_ids[cols],
        uv_gt=uv_gt,
        uv=uv_meas,
        is_outlier=is_outlier,
        depth=depth_dense[rows, cols],
    )
    ds = MultiViewDataset(cameras=cameras, point_ids=point_ids, points3d=points,
                          observations=obs, geometric_visibility=geo_vis, visibility=vis)
    ds.metadata = _build_metadata(cfg, ds)
    validate_dataset(ds)
    return ds


def dataset_statistics(ds: MultiViewDataset) -> dict[str, Any]:
    obs = ds.observations
    per_cam = ds.visibility.sum(axis=1)
    track = ds.visibility.sum(axis=0)
    inl = ~obs.is_outlier
    resid = obs.uv[inl] - obs.uv_gt[inl]
    out_err = np.linalg.norm(obs.uv[~inl] - obs.uv_gt[~inl], axis=1) if (~inl).any() else np.zeros(0)
    return {
        "num_cameras": ds.num_cameras,
        "num_points": ds.num_points,
        "num_observations": len(obs),
        "num_geometrically_visible": int(ds.geometric_visibility.sum()),
        "num_dropped": int((ds.geometric_visibility & ~ds.visibility).sum()),
        "num_outliers": int(obs.is_outlier.sum()),
        "observations_per_camera": per_cam.astype(int).tolist(),
        "points_seen_by_0_cameras": int((track == 0).sum()),
        "points_seen_by_ge2_cameras": int((track >= 2).sum()),
        "track_length_mean": float(track.mean()),
        "track_length_min": int(track.min()),
        "track_length_max": int(track.max()),
        "depth_m_min": float(obs.depth.min()) if len(obs) else None,
        "depth_m_max": float(obs.depth.max()) if len(obs) else None,
        "depth_m_mean": float(obs.depth.mean()) if len(obs) else None,
        "inlier_noise_px_empirical_std": float(resid.std()) if resid.size else None,
        "inlier_noise_px_max_abs": float(np.abs(resid).max()) if resid.size else None,
        "outlier_error_px_min": float(out_err.min()) if out_err.size else None,
        "points_bbox_min_m": ds.points3d.min(axis=0).tolist(),
        "points_bbox_max_m": ds.points3d.max(axis=0).tolist(),
    }


def _build_metadata(cfg: Mapping[str, Any], ds: MultiViewDataset) -> dict[str, Any]:
    dcfg = cfg["dataset"]
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": dcfg["name"],
        "generator": "mv3d.datasets.synthetic",
        "mv3d_version": __version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "seed": int(cfg["seed"]),
        "rng": "numpy PCG64; named streams points/noise/dropout/outliers via SeedSequence(seed, spawn_key=(crc32(name),))",
        "config_sha256": config_hash(cfg),
        "units": {"world": "metre", "intrinsics": "pixel", "image_coordinates": "pixel"},
        "conventions": dict(CONVENTIONS),
        "scene_type": dcfg["scene"]["type"],
        "noise_sigma_px": float(dcfg["noise"]["sigma_px"]),
        "dropout_probability": float(dcfg["dropout"]["probability"]),
        "outlier_fraction": float(dcfg["outliers"]["fraction"]),
        "visibility_model": "geometric (positive depth + inside image bounds); no occlusion",
        "statistics": dataset_statistics(ds),
        "note": "Synthetic geometric data. Any PNGs are point visualisations, not RGB renderings.",
    }
