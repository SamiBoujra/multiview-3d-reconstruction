"""Figures for the Phase 2 BA / SfM experiments (input: the ``summary`` list of dicts)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mv3d.visualization.style import apply_style, plt, save

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]


def _sel(summary, **kw):
    return [r for r in summary if all(r.get(k) == v for k, v in kw.items())]


def _xy(summary, x_key, stat="median", **kw):
    rows = sorted(_sel(summary, **kw), key=lambda r: r[x_key])
    x = np.array([r[x_key] for r in rows], float)
    y = np.array([np.nan if r[stat] is None else r[stat] for r in rows], float)
    return x, y


LINESTYLES = ["-", "--", ":", "-."]


def _lines(ax, summary, methods, x_key, metric, scale=1.0, logy=False, positive_x=False, stat="median", **kw):
    for i, (m, label) in enumerate(methods):
        x, y = _xy(summary, x_key, stat, method=m, metric=metric, **kw)
        if positive_x:
            keep = x > 0
            x, y = x[keep], y[keep]
        if x.size:
            ax.plot(x, y * scale, color=SERIES[i % 4], marker=MARKERS[i % 4], ms=7 - i, lw=2.2 - 0.4 * i,
                    ls=LINESTYLES[i % 4], label=label)
    if logy:
        ax.set_yscale("log")


def make_phase2_figures(summary: list[dict], out_dir) -> list[Path]:
    apply_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. SfM vs noise ----------------------------------------------------------
    if _sel(summary, study="sfm_noise"):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        kw = {"study": "sfm_noise"}
        _lines(axes[0], summary, [("sfm_every_cauchy", "incremental SfM"),
                                  ("same_cost_ba_from_gt", "same-cost BA from ground truth"),
                                  ("known_poses_dlt+lm", "triangulation, true cameras")],
               "sigma_px", "point_rmse_m", 1e3, True, True, **kw)
        axes[0].set(xlabel="pixel noise sigma [px]", ylabel="point RMSE [mm] (median of trials)",
                    title="3D points (after Sim(3) alignment)", xscale="log")
        _lines(axes[1], summary, [("sfm_every_cauchy", "incremental SfM")], "sigma_px", "rotation_err_deg_median",
               1.0, True, True, **kw)
        axes[1].set(xlabel="pixel noise sigma [px]", ylabel="median camera rotation error [deg]",
                    title="Camera rotations", xscale="log")
        _lines(axes[2], summary, [("sfm_every_cauchy", "incremental SfM")], "sigma_px", "center_err_m_median",
               1e3, True, True, **kw)
        axes[2].set(xlabel="pixel noise sigma [px]", ylabel="median camera centre error [mm]",
                    title="Camera centres", xscale="log")
        from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

        for ax in axes:
            ax.legend(loc="upper left", fontsize=8)
            ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(ScalarFormatter())
        axes[0].text(0.98, 0.03, "SfM and same-cost BA coincide (gap < 0.02 mm)", transform=axes[0].transAxes,
                     ha="right", va="bottom", fontsize=8)
        fig.suptitle("Incremental SfM vs pixel noise (8 cameras, 500 points, no outliers)")
        p = out / "sfm_noise.png"
        save(fig, p)
        written.append(p)

    # 2. SfM vs outliers ---------------------------------------------------------
    if _sel(summary, study="sfm_outliers"):
        methods = sorted({r["method"] for r in _sel(summary, study="sfm_outliers")} - {"known_poses_dlt+lm"})
        names = {"sfm_every_squared": "squared loss", "sfm_every_huber": "Huber loss",
                 "sfm_every_cauchy": "Cauchy loss", "sfm_every_cauchy_min_views_3": "Cauchy, points with >= 3 views"}
        order = [m for m in names if m in methods] + [m for m in methods if m not in names]
        mlist = [(m, names.get(m, m)) for m in order]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
        kw = {"study": "sfm_outliers"}
        _lines(axes[0, 0], summary, mlist, "outlier_fraction", "point_err_m_median", 1e3, **kw)
        axes[0, 0].set(xlabel="outlier fraction", ylabel="median point error [mm]", title="Point accuracy")
        _lines(axes[0, 1], summary, mlist, "outlier_fraction", "gross_error_points", 1.0, stat="mean", **kw)
        axes[0, 1].set(xlabel="outlier fraction", ylabel="points with error > 5 cm (mean per trial)",
                       title="Gross point errors")
        _lines(axes[1, 0], summary, mlist, "outlier_fraction", "rotation_err_deg_median", 1.0, **kw)
        axes[1, 0].set(xlabel="outlier fraction", ylabel="median rotation error [deg]", title="Camera rotations")
        _lines(axes[1, 1], summary, mlist, "outlier_fraction", "time_s", 1.0, **kw)
        axes[1, 1].set(xlabel="outlier fraction", ylabel="SfM run time [s] (median)", title="Run time")
        for ax in axes.ravel():
            ax.legend(fontsize=8)
        fig.suptitle("Incremental SfM vs outlier fraction (sigma = 0.5 px)")
        fig.subplots_adjust(hspace=0.38)
        p = out / "sfm_outliers.png"
        save(fig, p)
        written.append(p)

    # 3. BA strategy -------------------------------------------------------------
    rows = _sel(summary, study="ba_strategy")
    if rows:
        modes = ["ba_none", "ba_final", "ba_every"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, (metric, scale, label) in zip(axes, [("point_err_m_median", 1e3, "median point error [mm]"),
                                                     ("center_err_m_median", 1e3, "median centre error [mm]"),
                                                     ("time_s", 1.0, "run time [s]")]):
            vals = []
            for m in modes:
                r = _sel(rows, method=m, metric=metric)
                vals.append(r[0]["median"] * scale if r and r[0]["median"] is not None else np.nan)
            ax.bar(range(3), vals, color=SERIES[:3])
            ax.set_xticks(range(3), ["no BA", "final BA\nonly", "BA after every\nregistration"], fontsize=9)
            ax.set_ylabel(label)
        fig.suptitle("Bundle-adjustment strategy (sigma = 0.5 px, 20 % outliers; medians)")
        p = out / "ba_strategy.png"
        save(fig, p)
        written.append(p)

    # 4. Layouts -----------------------------------------------------------------
    rows = _sel(summary, study="layouts")
    if rows:
        layouts = sorted({r["layout"] for r in rows})
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
        w = 0.38
        for i, (m, metric, label) in enumerate([("sfm_every_cauchy", "point_rmse_m", "SfM"),
                                                 ("known_poses_dlt+lm", "point_rmse_m", "true cameras")]):
            vals = [(_sel(rows, layout=lay, method=m, metric=metric) or [{"median": np.nan}])[0]["median"] * 1e3
                    for lay in layouts]
            axes[0].bar(np.arange(len(layouts)) + (i - 0.5) * w, vals, w, color=SERIES[i], label=label)
        axes[0].set_xticks(range(len(layouts)), layouts)
        axes[0].set(ylabel="point RMSE [mm] (median)", title="Calibrated reconstruction")
        axes[0].legend()
        params = ["fx", "fy", "cx", "cy"]
        for i, prm in enumerate(params):
            vals = [(_sel(rows, layout=lay, method="self_calibration_ba", metric=f"{prm}_err_px")
                     or [{"median": np.nan}])[0]["median"] for lay in layouts]
            axes[1].bar(np.arange(len(layouts)) + (i - 1.5) * 0.2, np.maximum(vals, 1e-3), 0.2, color=SERIES[i],
                        label=prm)
        axes[1].set_yscale("log")
        axes[1].set_xticks(range(len(layouts)), layouts)
        axes[1].set(ylabel="|error| after self-calibrating BA [px] (median)",
                    title="Intrinsics recovered by BA (start: fx +2 %, fy -1 %, cx +3, cy -2 px)")
        axes[1].legend()
        fig.suptitle("Camera layout (sigma = 0.5 px)")
        p = out / "layouts.png"
        save(fig, p)
        written.append(p)
    return written
