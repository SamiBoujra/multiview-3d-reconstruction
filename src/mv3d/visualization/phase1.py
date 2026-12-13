"""Figures for the Phase 1 geometry experiments (input: the ``summary`` list of dicts)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mv3d.visualization.style import TEXT_2, apply_style, plt, save

# Fixed categorical order (validated reference palette), with distinct markers so
# identity never relies on colour alone.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]


def _select(summary, **kw):
    return [r for r in summary if all(r.get(k) == v for k, v in kw.items())]


def _series(summary, x_key, **kw):
    rows = sorted(_select(summary, **kw), key=lambda r: r[x_key])
    x = np.array([r[x_key] for r in rows], dtype=float)
    y = np.array([np.nan if r["median"] is None else r["median"] for r in rows], dtype=float)
    p90 = np.array([np.nan if r["p90"] is None else r["p90"] for r in rows], dtype=float)
    return x, y, p90


def _plot_methods(ax, summary, methods, x_key, logx, logy, **kw):
    for i, m in enumerate(methods):
        x, y, p90 = _series(summary, x_key, method=m, **kw)
        if logx:
            keep = x > 0
            x, y, p90 = x[keep], y[keep], p90[keep]
        if x.size == 0:
            continue
        ax.plot(x, y, color=SERIES[i], marker=MARKERS[i], ms=6, lw=1.8, label=f"{m} (median)")
        ax.fill_between(x, y, p90, color=SERIES[i], alpha=0.12, lw=0)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")


def make_phase1_figures(summary: list[dict], out_dir) -> list[Path]:
    apply_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. Triangulation vs noise -------------------------------------------------
    if _select(summary, study="noise", task="triangulation"):
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        methods = ["dlt", "midpoint", "dlt+lm"]
        _plot_methods(ax, summary, methods, "sigma_px", True, True, study="noise", task="triangulation",
                      metric="point_rmse_m")
        x, y, _ = _series(summary, "sigma_px", study="noise", task="triangulation", metric="point_rmse_m",
                          method="dlt+lm")
        k = x > 0
        if k.any():
            ref = y[k][np.argmin(np.abs(x[k] - 0.5))] / 0.5
            ax.plot(x[k], ref * x[k], color=TEXT_2, ls="--", lw=1, label="slope 1 reference (error ∝ σ)")
        ax.set_xlabel("pixel noise σ [px]")
        ax.set_ylabel("3D point RMSE [m]")
        ax.set_title("Triangulation with known cameras (8 views)\nshaded: median to p90 over trials")
        ax.legend(loc="upper left")
        written.append(out / "noise_triangulation.png")
        save(fig, written[-1])

    # 2. PnP vs noise ---------------------------------------------------------------
    if _select(summary, study="noise", task="pnp"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        methods = ["ours_dlt", "ours_dlt+lm", "cv2_iterative", "cv2_sqpnp"]
        for ax, metric, label in zip(axes, ("rotation_deg", "center_m"),
                                     ("rotation error [deg]", "camera centre error [m]")):
            _plot_methods(ax, summary, methods, "sigma_px", True, True, study="noise", task="pnp", metric=metric)
            ax.set_xlabel("pixel noise σ [px]")
            ax.set_ylabel(label)
        axes[0].set_title("PnP: rotation error")
        axes[1].set_title("PnP: camera centre error")
        axes[1].legend(loc="upper left")
        fig.suptitle("Absolute pose from known 3D points (~500 points per camera, 8 cameras × trials)", y=1.02)
        fig.tight_layout()
        written.append(out / "noise_pnp.png")
        save(fig, written[-1])

    # 3. Relative pose vs noise -------------------------------------------------------
    if _select(summary, study="noise", task="relative_pose"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        methods = ["ours_8pt_linear", "ours_8pt+lm", "cv2_5pt_ransac", "cv2_5pt_usac_magsac"]
        for ax, metric, label in zip(axes, ("rotation_deg", "t_direction_deg"),
                                     ("rotation error [deg]", "translation direction error [deg]")):
            _plot_methods(ax, summary, methods, "sigma_px", True, True, study="noise", task="relative_pose",
                          metric=metric)
            ax.set_xlabel("pixel noise σ [px]")
            ax.set_ylabel(label)
        axes[0].set_title("Relative pose: rotation")
        axes[1].set_title("Relative pose: translation direction")
        axes[1].legend(loc="upper left")
        fig.suptitle("Two-view relative pose, adjacent cameras 45° apart", y=1.02)
        fig.tight_layout()
        written.append(out / "noise_relative_pose.png")
        save(fig, written[-1])

    # 4. Outlier sweep ---------------------------------------------------------------
    if _select(summary, study="outliers"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        methods = ["ours_non_robust", "ours_ransac", "cv2_ransac"]
        _plot_methods(axes[0, 0], summary, methods, "outlier_fraction", False, True, study="outliers", task="pnp",
                      metric="center_m")
        axes[0, 0].set_ylabel("camera centre error [m]")
        axes[0, 0].set_title("PnP (σ = 0.5 px)")
        axes[0, 0].legend(loc="center right")
        methods_e = ["ours_non_robust", "ours_ransac", "cv2_5pt_ransac", "cv2_5pt_usac_magsac"]
        _plot_methods(axes[0, 1], summary, methods_e, "outlier_fraction", False, True, study="outliers",
                      task="relative_pose", metric="rotation_deg")
        axes[0, 1].set_ylabel("rotation error [deg]")
        axes[0, 1].set_title("Relative pose (σ = 0.5 px)")
        axes[0, 1].legend(loc="center right")
        ax = axes[1, 0]
        for i, (task, lab) in enumerate((("pnp", "PnP: 6-point DLT samples"),
                                         ("relative_pose", "relative pose: 8-point samples"))):
            x, y, p90 = _series(summary, "outlier_fraction", study="outliers", task=task, method="ours_ransac",
                                metric="iterations")
            ax.plot(x, y, color=SERIES[i], marker=MARKERS[i], label=lab)
            ax.fill_between(x, y, p90, color=SERIES[i], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_ylabel("RANSAC iterations (ours)")
        ax.set_title("Adaptive RANSAC iterations (cap 10 000)")
        ax.legend(loc="upper left")
        ax = axes[1, 1]
        x, y, p90 = _series(summary, "outlier_fraction", study="outliers", task="triangulation",
                            metric="point_median_m")
        ax.plot(x, y, color=SERIES[0], marker=MARKERS[0], label="DLT + LM (non-robust), median point error")
        ax.fill_between(x, y, p90, color=SERIES[0], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_ylabel("3D point error [m]")
        ax.set_title("Triangulation with known cameras, no outlier rejection")
        ax.legend(loc="upper left")
        for ax in axes.flat:
            ax.set_xlabel("outlier fraction of observations")
        fig.tight_layout()
        written.append(out / "outlier_sweep.png")
        save(fig, written[-1])

    # 5. Trajectory study --------------------------------------------------------------
    if _select(summary, study="trajectory"):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        variants = sorted({r["method"] for r in _select(summary, study="trajectory")})
        axes_ = ["x", "y", "z"]
        width = 0.8 / len(axes_)
        for i, a in enumerate(axes_):
            vals = [(_select(summary, study="trajectory", method=v, metric=f"rmse_{a}_m") or [{"median": np.nan}])[0]
                    ["median"] for v in variants]
            xs = np.arange(len(variants)) + (i - 1) * width
            ax.bar(xs, np.array(vals) * 1e3, width=width * 0.92, color=SERIES[i], label=f"{a} (world axis)")
        ax.set_xticks(np.arange(len(variants)), variants)
        ax.set_ylabel("median per-axis RMSE [mm]")
        ax.set_title("Triangulation error per world axis (σ = 0.5 px, DLT + LM)\nZ is vertical")
        ax.legend(loc="upper right")
        ax.grid(axis="x", visible=False)
        written.append(out / "trajectory_axes.png")
        save(fig, written[-1])
    return written
