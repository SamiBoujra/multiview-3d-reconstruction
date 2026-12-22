"""Metrics for dense outputs against exact ground truth.

* Disparity maps: density, end-point error, bad-tau rates (Middlebury / KITTI style).
  They are evaluated on non-occluded pixels with a ground-truth surface.
* Depth maps: density and absolute depth errors; "within tau" counts missing
  estimates as failures, so it combines accuracy and completeness.
* Normal maps: angle between estimated and true surface normals (camera frame), on
  pixels with a depth estimate.
* Point clouds (Knapitsch et al., Tanks and Temples, SIGGRAPH 2017):
  - precision(tau): fraction of points within tau of the true surface (exact
    point-to-face distance);
  - recall(tau): fraction of ground-truth surface samples with a point within tau;
  - F(tau) = 2PR / (P + R).
  The ground-truth samples are the surface *observed* by at least ``min_views`` of the
  evaluation cameras (:func:`observed_surface_samples`). Surface that no camera sees,
  e.g. under the boxes, does not count against recall.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from mv3d.camera.pinhole import PinholeCamera
from mv3d.datasets.rendered import Face, point_to_surface_distance


def disparity_metrics(d: np.ndarray, d_gt: np.ndarray, mask: np.ndarray, taus=(0.5, 1.0, 2.0)) -> dict:
    e = np.abs(np.asarray(d, float) - d_gt)[mask]
    ok = np.isfinite(e)
    out = {"density": float(ok.mean()) if ok.size else float("nan"),
           "epe_px": float(e[ok].mean()) if ok.any() else float("nan"),
           "median_err_px": float(np.median(e[ok])) if ok.any() else float("nan")}
    for t in taus:
        out[f"bad_{t:g}"] = float(np.mean(e[ok] > t)) if ok.any() else float("nan")
    return out


def ground_truth_normals(faces: list[Face], cam: PinholeCamera, face_id: np.ndarray) -> np.ndarray:
    """(H, W, 3) true unit normals in ``cam``'s frame (NaN where no face)."""
    out = np.full(face_id.shape + (3,), np.nan)
    for i, f in enumerate(faces):
        out[face_id == i] = cam.R_cw @ f.normal
    return out


def normal_metrics(n: np.ndarray, n_gt: np.ndarray, valid: np.ndarray, taus_deg=(5.0, 10.0, 20.0)) -> dict:
    """Angular error (degrees) of normals ``n`` against ``n_gt`` on ``valid`` pixels."""
    m = valid & np.all(np.isfinite(n_gt), axis=-1) & np.all(np.isfinite(n), axis=-1)
    if not m.any():
        return {"normal_median_deg": float("nan")} | {f"normal_within_{t:g}deg": float("nan") for t in taus_deg}
    a, b = np.asarray(n, float)[m], n_gt[m]
    cosang = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return {"normal_median_deg": float(np.median(ang))} | {f"normal_within_{t:g}deg": float(np.mean(ang <= t))
                                                          for t in taus_deg}


def depth_metrics(z: np.ndarray, z_gt: np.ndarray, mask: np.ndarray | None = None,
                  taus_m=(0.002, 0.005, 0.01, 0.02, 0.05)) -> dict:
    m = np.isfinite(z_gt) if mask is None else (mask & np.isfinite(z_gt))
    e = np.abs(np.asarray(z, float) - z_gt)[m]
    ok = np.isfinite(e)
    out = {"density": float(ok.mean()) if ok.size else float("nan"),
           "median_abs_err_m": float(np.median(e[ok])) if ok.any() else float("nan"),
           "mean_abs_err_m": float(np.mean(e[ok])) if ok.any() else float("nan")}
    with np.errstate(invalid="ignore"):
        rel = e / z_gt[m]
    out["median_rel_err"] = float(np.median(rel[ok])) if ok.any() else float("nan")
    for t in taus_m:
        out[f"within_{t * 1000:g}mm"] = float(np.mean(np.where(ok, e, np.inf) <= t)) if ok.size else float("nan")
        out[f"est_over_{t * 1000:g}mm"] = float(np.mean(e[ok] > t)) if ok.any() else float("nan")
    return out


def observed_surface_samples(cams: list[PinholeCamera], depths: list[np.ndarray], stride: int = 2,
                             min_views: int = 2, rel_tol: float = 0.005, voxel: float = 0.005) -> np.ndarray:
    """Points of the true surface seen by at least ``min_views`` cameras.

    Ground-truth depth maps (inf = background) are back-projected every ``stride``
    pixels. Each point is counted as seen by a camera when it projects inside the
    image with a depth within ``rel_tol`` of that camera's ground-truth depth.
    The points are then reduced to one per ``voxel``.
    """
    from mv3d.mvs.fusion import voxel_downsample

    pts = []
    for cam, D in zip(cams, depths):
        H, W = D.shape
        vv, uu = np.mgrid[0:H:stride, 0:W:stride]
        z = D[vv, uu]
        ok = np.isfinite(z)
        pts.append(cam.backproject(np.column_stack([uu[ok], vv[ok]]).astype(float), z[ok]))
    P, _ = voxel_downsample(np.concatenate(pts), voxel)
    seen = np.zeros(len(P), int)
    for cam, D in zip(cams, depths):
        H, W = D.shape
        p = cam.project(P)
        u, v = np.rint(p.uv[:, 0]), np.rint(p.uv[:, 1])
        ok = p.in_front & np.isfinite(u) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        zt = np.full(len(P), np.nan)
        zt[ok] = D[v[ok].astype(int), u[ok].astype(int)]
        with np.errstate(invalid="ignore"):
            seen += ok & (np.abs(zt - p.depth) <= rel_tol * p.depth)
    return P[seen >= min_views]


def cloud_metrics(points: np.ndarray, faces: list[Face], gt_samples: np.ndarray,
                  taus_m=(0.002, 0.005, 0.01, 0.02)) -> dict:
    """Precision / recall / F-score (see module docstring) and distance statistics."""
    P = np.asarray(points, float)
    out = {"num_points": int(len(P)), "num_gt_samples": int(len(gt_samples))}
    if len(P) == 0:
        for t in taus_m:
            out |= {f"precision_{t * 1000:g}mm": 0.0, f"recall_{t * 1000:g}mm": 0.0, f"fscore_{t * 1000:g}mm": 0.0}
        return out
    d_acc = point_to_surface_distance(faces, P)
    d_comp, _ = cKDTree(P).query(gt_samples, k=1)
    out |= {"accuracy_median_m": float(np.median(d_acc)), "accuracy_p90_m": float(np.percentile(d_acc, 90)),
            "completeness_median_m": float(np.median(d_comp))}
    for t in taus_m:
        pr = float(np.mean(d_acc <= t))
        rc = float(np.mean(d_comp <= t))
        out |= {f"precision_{t * 1000:g}mm": pr, f"recall_{t * 1000:g}mm": rc,
                f"fscore_{t * 1000:g}mm": 2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0}
    return out
