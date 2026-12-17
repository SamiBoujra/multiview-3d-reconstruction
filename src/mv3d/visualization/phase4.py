"""Figures for the Phase 4 dense-reconstruction experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mv3d.visualization.style import apply_style, plt, save

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e6bd8", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
METHOD_LABELS = {"bm_zncc": "block matching, ZNCC 9x9", "sgm_census": "SGM, census",
                 "sgm_zncc": "SGM, ZNCC 9x9", "opencv_sgbm": "OpenCV SGBM (reference)"}
VARIANT_LABELS = {"fronto_mean4": "fronto, mean of 4", "fronto_best2of4": "fronto, best 2 of 4",
                  "fronto_ground_best2of4": "fronto+ground, best 2 of 4",
                  "fronto_ground_best2of4_sgm": "fronto+ground, best 2 of 4, SGM",
                  "fronto_ground_best2of4_sgm_fill": "fronto+ground, SGM, fill textureless",
                  "fronto_ground_mean2": "fronto+ground, mean of 2",
                  "fronto_ground_best3of6": "fronto+ground, best 3 of 6"}


def _get(summary, study, variant, metric, group="", stat="median"):
    for r in summary:
        if r["study"] == study and r["variant"] == variant and r["metric"] == metric and r["group"] == group:
            return r[stat]
    return None


def _nan(x):
    return np.nan if x is None else x


def _variants(summary, study, metric):
    seen = []
    for r in summary:
        if r["study"] == study and r["metric"] == metric and r["variant"] not in seen:
            seen.append(r["variant"])
    return seen


def make_phase4_figures(summary: list[dict], examples: dict, out_dir) -> list[Path]:
    apply_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    methods = [m for m in METHOD_LABELS if _get(summary, "two_view", m, "epe_px", "B=0.2") is not None]
    baselines = sorted({float(r["group"][2:]) for r in summary if r["study"] == "two_view" and r["group"].startswith("B=")})

    # 1. two-view example --------------------------------------------------------------
    tv = examples.get("two_view")
    if tv:
        dg = np.asarray(tv["d_gt"])
        lo, hi = np.nanpercentile(dg, 1), np.nanpercentile(dg, 99)
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
        axes[0, 0].imshow(tv["left"], cmap="gray", vmin=0, vmax=255)
        axes[0, 0].set_title("rectified left image (B = 0.2 m)")
        im = axes[0, 1].imshow(dg, cmap="viridis", vmin=lo, vmax=hi)
        axes[0, 1].set_title("ground truth (non-occluded pixels)")
        for ax, m in zip([axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]], methods):
            ax.imshow(tv[f"d_{m}"], cmap="viridis", vmin=lo, vmax=hi)
            err = np.abs(np.asarray(tv[f"d_{m}"]) - dg)
            ok = np.isfinite(err)
            ax.set_title(f"{METHOD_LABELS[m]}\nmedian error {np.median(err[ok]):.2f} px, "
                         f"> 1 px: {np.mean(err[ok] > 1) * 100:.1f} %")
        for ax in axes.ravel():
            ax.axis("off")
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
        cb.set_label("disparity [px]; white = no estimate")
        fig.suptitle("Two-view stereo on a rendered parallel rig (scene 0, view 0)")
        p = out / "two_view_example.png"
        save(fig, p)
        written.append(p)

    # 2. two-view metrics --------------------------------------------------------------
    if methods:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        for i, m in enumerate(methods):
            kw = dict(color=SERIES[i], marker=MARKERS[i], label=METHOD_LABELS[m])
            axes[0].plot(baselines, [_nan(_get(summary, "two_view", m, "bad_1", f"B={b:g}")) * 100 for b in baselines], **kw)
            axes[1].plot(baselines, [_nan(_get(summary, "two_view", m, "density", f"B={b:g}")) * 100 for b in baselines], **kw)
            sl = ["0_30", "30_60", "60_75", "75_90"]
            axes[2].plot(range(len(sl)), [_nan(_get(summary, "two_view", m, f"median_err_px_slant_{s}", "B=0.2")) for s in sl],
                         **kw)
        axes[0].set(xlabel="baseline B [m]", ylabel="estimates off by > 1 px [%]", title="Error rate (bad-1)")
        axes[1].set(xlabel="baseline B [m]", ylabel="non-occluded pixels with an estimate [%]", title="Density")
        axes[2].set_xticks(range(4), ["0-30", "30-60", "60-75", "75-90"])
        axes[2].set(xlabel="surface slant to the viewing ray [deg]", ylabel="median |error| [px]",
                    title="Error vs slant (B = 0.2 m)")
        for ax in axes[:2]:
            ax.set_xticks(baselines)
        axes[0].legend(fontsize=8)
        fig.suptitle("Two-view stereo vs baseline (medians over rigs and scenes)")
        p = out / "two_view_metrics.png"
        save(fig, p)
        written.append(p)

        # 3. depth error vs theory and pixel locking ----------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        zs = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        for i, b in enumerate(baselines):
            meas = [_nan(_get(summary, "two_view", "sgm_zncc", f"depth_sigma_m_Z{z:g}", f"B={b:g}")) * 1000 for z in zs]
            pred = [_nan(_get(summary, "two_view", "sgm_zncc", f"depth_pred_m_Z{z:g}", f"B={b:g}")) * 1000 for z in zs]
            zc = [z + 0.25 for z in zs[:-1]] + [5.5]
            axes[0].plot(zc, meas, color=SERIES[i], marker="o", label=f"measured, B = {b:g} m")
            axes[0].plot(zc, pred, color=SERIES[i], ls="--", label=f"Z² σ_d / (f B), B = {b:g} m")
        axes[0].set_yscale("log")
        axes[0].set(xlabel="true depth Z [m]", ylabel="robust std of depth error [mm]",
                    title="Depth error vs prediction (SGM, ZNCC)")
        axes[0].legend(fontsize=7.5, ncol=2)
        x = (np.arange(10) + 0.5) / 10
        for i, m in enumerate(methods):
            y = [_nan(_get(summary, "two_view", m, f"lock_mean_err_bin{b}", "B=0.2")) for b in range(10)]
            axes[1].plot(x, y, color=SERIES[i], marker=MARKERS[i], label=METHOD_LABELS[m])
        axes[1].axhline(0, color="0.4", lw=0.8)
        axes[1].set(xlabel="fractional part of the true disparity", ylabel="mean signed error [px]",
                    title="Pixel locking (B = 0.2 m, |error| < 1 px)")
        axes[1].legend(fontsize=8)
        p = out / "two_view_theory.png"
        save(fig, p)
        written.append(p)

    # 4. MVS depth-map example ---------------------------------------------------------
    mv = examples.get("mvs")
    if mv and "depth_fronto_best2of4" in mv and "depth_fronto_ground_best2of4" in mv:
        zg = np.asarray(mv["depth_gt"])
        fin = np.isfinite(zg)
        lo, hi = np.percentile(zg[fin], 1), np.percentile(zg[fin], 99)
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
        axes[0, 0].imshow(mv["image"], cmap="gray", vmin=0, vmax=255)
        axes[0, 0].set_title("reference image (view 0)")
        im = axes[0, 1].imshow(np.where(fin, zg, np.nan), cmap="magma", vmin=lo, vmax=hi)
        axes[0, 1].set_title("ground-truth depth")
        axes[0, 2].imshow(mv["depth_fronto_ground_best2of4"], cmap="magma", vmin=lo, vmax=hi)
        axes[0, 2].set_title("plane sweep, fronto + ground planes")
        for ax, key, ttl in ((axes[1, 0], "depth_fronto_best2of4", "fronto-parallel planes only"),
                             (axes[1, 1], "depth_fronto_ground_best2of4", "fronto + ground planes")):
            e = np.abs(np.asarray(mv[key]) - zg) * 1000
            ime = ax.imshow(e, cmap="inferno", vmin=0, vmax=20)
            ok = np.isfinite(e)
            ax.set_title(f"|depth error|, {ttl}\nmedian {np.median(e[ok]):.1f} mm")
        cbe = fig.colorbar(ime, ax=[axes[1, 0], axes[1, 1]], shrink=0.8, pad=0.02)
        cbe.set_label("|error| [mm], clipped at 20")
        cbd = fig.colorbar(im, ax=[axes[0, 1], axes[0, 2]], shrink=0.8, pad=0.02)
        cbd.set_label("depth [m]")
        if "depth_fronto_ground_best2of4_sgm" in mv:
            e = np.abs(np.asarray(mv["depth_fronto_ground_best2of4_sgm"]) - zg) * 1000
            axes[1, 2].imshow(e, cmap="inferno", vmin=0, vmax=20)
            ok = np.isfinite(e)
            axes[1, 2].set_title(f"|depth error|, fronto + ground + SGM\nmedian {np.median(e[ok]):.1f} mm")
        for ax in axes.ravel():
            ax.axis("off")
        fig.suptitle("Plane-sweep depth maps (scene 0, ground-truth poses); white = no estimate")
        p = out / "mvs_depth_example.png"
        save(fig, p)
        written.append(p)

    # 5. MVS variants ----------------------------------------------------------------
    var = [v for v in VARIANT_LABELS if _get(summary, "mvs", v, "median_abs_err_m", "all_refs") is not None]
    if var:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
        specs = [("median_abs_err_m", 1e3, "median |depth error| [mm]"), ("within_5mm", 100, "GT pixels within 5 mm [%]"),
                 ("density", 100, "pixels with an estimate [%]"), ("time_s", 1, "time per view [s]")]
        for ax, (metric, sc_, lab) in zip(axes, specs):
            vals = [_nan(_get(summary, "mvs", v, metric, "all_refs")) * sc_ for v in var]
            ax.bar(range(len(var)), vals, color=[SERIES[i % 6] for i in range(len(var))])
            ax.set_xticks(range(len(var)), [VARIANT_LABELS[v] for v in var], fontsize=8, rotation=40, ha="right",
                          rotation_mode="anchor")
            ax.set_ylabel(lab)
        fig.suptitle("Plane-sweep depth maps: variants (median over 4 reference views x scenes)")
        fig.subplots_adjust(bottom=0.32, wspace=0.3)
        p = out / "mvs_variants.png"
        save(fig, p)
        written.append(p)

    # 6. Fusion ----------------------------------------------------------------------
    taus = [1, 2, 5, 10, 20]
    have = [v for v in ("fused_ground_truth", "fused_sfm") if _get(summary, "mvs", v, "fscore_5mm", "min_consistent=2") is not None]
    if have:
        fig = plt.figure(figsize=(18, 5.2))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
        ax0, ax1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        labels = {"fused_ground_truth": "dense, ground-truth poses", "fused_sfm": "dense, SfM poses",
                  "sparse_sfm": "sparse SfM points"}
        for i, v in enumerate(have + ["sparse_sfm"]):
            grp = "" if v == "sparse_sfm" else "min_consistent=2"
            for metric, ls in (("fscore", "-"), ("recall", ":")):
                y = [_get(summary, "mvs", v, f"{metric}_{t}mm", grp) for t in taus]
                if all(val is None for val in y):
                    continue
                ax0.plot(taus, [_nan(val) for val in y], color=SERIES[i], ls=ls, marker=MARKERS[i],
                         label=f"{labels[v]}: {'F-score' if metric == 'fscore' else 'recall'}")
        ax0.set_xscale("log")
        ax0.set_xticks(taus, [str(t) for t in taus])
        ax0.set(xlabel="threshold τ [mm]", ylabel="score", ylim=(0, 1.02), title="Fused cloud vs observed true surface")
        ax0.legend(fontsize=7.5)
        mcs = [1, 2, 3]
        for i, v in enumerate(have):
            ax1.plot(mcs, [_nan(_get(summary, "mvs", v, "precision_5mm", f"min_consistent={m}")) for m in mcs],
                     color=SERIES[i], marker="o", label=f"{labels[v]}: precision @ 5 mm")
            ax1.plot(mcs, [_nan(_get(summary, "mvs", v, "recall_5mm", f"min_consistent={m}")) for m in mcs],
                     color=SERIES[i], marker="s", ls=":", label=f"{labels[v]}: recall @ 5 mm")
        ax1.set_xticks(mcs)
        ax1.set(xlabel="agreeing neighbours required", ylabel="score", ylim=(0, 1.02),
                title="Fusion consistency threshold")
        ax1.legend(fontsize=7.5)
        fu = examples.get("fusion", {})
        if "ground_truth" in fu:
            ax2 = fig.add_subplot(gs[2])
            P = np.asarray(fu["ground_truth"]["points"])
            d = np.asarray(fu["ground_truth"]["dist"]) * 1000
            order = np.argsort(P[:, 2])
            sc = ax2.scatter(P[order, 0], P[order, 1], c=np.clip(d[order], 0, 10), s=0.4, cmap="viridis", vmin=0, vmax=10)
            ax2.set_aspect("equal")
            ax2.set(xlabel="X [m]", ylabel="Y [m]", title=f"fused cloud, top view ({len(P)} points, 1 cm voxels)")
            cb = fig.colorbar(sc, ax=ax2, shrink=0.8)
            cb.set_label("distance to true surface [mm], clipped at 10")
        fig.suptitle("Depth-map fusion, 32 views (medians over scenes)")
        p = out / "fusion.png"
        save(fig, p)
        written.append(p)
    return written
