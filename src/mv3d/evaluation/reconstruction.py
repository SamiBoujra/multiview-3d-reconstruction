"""Accuracy of a reconstruction against synthetic ground truth (after Sim(3) alignment)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mv3d.evaluation.alignment import Similarity, umeyama
from mv3d.geometry.rotations import rotation_error_deg


def align_to_ground_truth(R_cw: np.ndarray, t_cw: np.ndarray, registered: np.ndarray,
                          gt_centers: np.ndarray) -> Similarity:
    """Similarity mapping the estimate onto the ground truth, fitted on camera centres."""
    reg = np.flatnonzero(registered)
    C_est = np.stack([-R_cw[v].T @ t_cw[v] for v in reg])
    return umeyama(C_est, gt_centers[reg])


def evaluate_reconstruction(R_cw: np.ndarray, t_cw: np.ndarray, registered: np.ndarray, points: np.ndarray,
                            obs: np.ndarray, gt_R: Sequence[np.ndarray], gt_centers: np.ndarray,
                            gt_points: np.ndarray, gt_mask: np.ndarray, gt_is_outlier: np.ndarray,
                            uv: np.ndarray | None = None, intrinsics: Sequence | None = None,
                            gross_error_m: float = 0.05) -> dict:
    """Metrics for a reconstruction with ``V`` cameras and ``N`` points.

    Alignment: Umeyama similarity on the registered camera centres (needs >= 3).
    Returned keys (all floats/ints; NaN if undefined):

    * ``registered_fraction``; ``completeness``: fraction of ground-truth points
      reconstructed (among those observed in >= 2 views);
    * ``rotation_err_deg_{median,max}``; ``center_err_m_{median,max}``;
    * ``point_rmse_m``, ``point_err_m_median``, ``point_err_m_p99``; ``gross_error_points``:
      number of reconstructed points farther than ``gross_error_m`` from the truth;
    * ``reproj_rms_px`` over the observations used, per coordinate (needs ``uv`` and
      distortion-free ``intrinsics``);
    * ``outlier_contamination``: fraction of the used observations that are true outliers;
    * ``inlier_recall``: fraction of the true inlier observations of reconstructed points
      (in registered views) that are used.
    """
    out = {"registered_fraction": float(registered.mean())}
    valid = np.all(np.isfinite(points), axis=1)
    observable = gt_mask.sum(1) >= 2
    out["completeness"] = float((valid & observable).sum() / max(observable.sum(), 1))
    nan_keys = ["rotation_err_deg_median", "rotation_err_deg_max", "center_err_m_median", "center_err_m_max",
                "point_rmse_m", "point_err_m_median", "point_err_m_p99", "scale", "gross_error_points"]
    if registered.sum() < 3:
        out.update({k: float("nan") for k in nan_keys})
    else:
        sim = align_to_ground_truth(R_cw, t_cw, registered, gt_centers)
        reg = np.flatnonzero(registered)
        rot, cen = [], []
        for v in reg:
            Ra, ta = sim.apply_pose(R_cw[v], t_cw[v])
            rot.append(rotation_error_deg(Ra, gt_R[v]))
            cen.append(np.linalg.norm(-Ra.T @ ta - gt_centers[v]))
        pe = np.linalg.norm(sim.apply(points[valid]) - gt_points[valid], axis=1)
        out.update({
            "rotation_err_deg_median": float(np.median(rot)), "rotation_err_deg_max": float(np.max(rot)),
            "center_err_m_median": float(np.median(cen)), "center_err_m_max": float(np.max(cen)),
            "point_rmse_m": float(np.sqrt(np.mean(pe**2))) if pe.size else float("nan"),
            "point_err_m_median": float(np.median(pe)) if pe.size else float("nan"),
            "point_err_m_p99": float(np.percentile(pe, 99)) if pe.size else float("nan"),
            "scale": sim.s,
            "gross_error_points": float(np.sum(pe > gross_error_m)),
        })
    used = obs & valid[:, None] & registered[None, :]
    out["num_points"] = int(valid.sum())
    out["num_observations"] = int(used.sum())
    out["outlier_contamination"] = float((used & gt_is_outlier).sum() / max(used.sum(), 1))
    true_inl = gt_mask & ~gt_is_outlier & valid[:, None] & registered[None, :]
    out["inlier_recall"] = float((used & true_inl).sum() / max(true_inl.sum(), 1))
    if uv is not None and intrinsics is not None and used.any():
        sq = []
        for v in np.flatnonzero(registered):
            m = used[:, v]
            if m.any():
                Xc = points[m] @ R_cw[v].T + t_cw[v]
                pred = intrinsics[v].normalized_to_pixel(Xc[:, :2] / Xc[:, 2:3])
                sq.append(np.sum((pred - uv[m, v]) ** 2, axis=1))
        sq = np.concatenate(sq)
        out["reproj_rms_px"] = float(np.sqrt(np.mean(sq) / 2.0))
    else:
        out["reproj_rms_px"] = float("nan")
    return out
