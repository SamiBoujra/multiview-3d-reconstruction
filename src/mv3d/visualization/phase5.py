"""Figures for the Phase 5 PatchMatch experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mv3d.visualization.style import apply_style, plt, save

SERIES = ["#257de0", "#f47230", "#00b894", "#8e6bd8", "#f2a600", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LABELS = {"sweep": "plane sweep (Phase 4)", "pm": "PatchMatch, random init", "pm_bilateral": "PatchMatch, bilateral",
          "pm_init_sweep": "PatchMatch from sweep, 4 it.", "pm_init_sweep_12": "PatchMatch from sweep, 12 it."}
RUN_LABELS = {"sweep_ground_truth": "plane sweep, true poses",
              "pm_init_sweep_ground_truth": "PatchMatch from sweep, true poses",
              "pm_init_sweep_sfm": "PatchMatch from sweep, SfM poses",
              "pm_ground_truth": "PatchMatch, true poses", "pm_sfm": "PatchMatch, SfM poses"}


def _get(summary, study, variant, metric, group="", stat="median"):
    for r in summary:
        if r["study"] == study and r["variant"] == variant and r["metric"] == metric and r["group"] == group:
            return r[stat]
    return None


def _nan(x):
    return np.nan if x is None else x


def _label(m):
    return LABELS.get(m, m)


def _normal_rgb(n):
    n = np.asarray(n, float)
    rgb = 0.5 * (1.0 - n)  # normals face the camera (z < 0): map to light colours
    rgb[~np.all(np.isfinite(n), axis=-1)] = 1.0
    return np.clip(rgb, 0, 1)


def make_phase5_figures(summary: list[dict], examples: dict, out_dir) -> list[Path]:
    apply_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    methods = [m for m in LABELS if _get(summary, "depth_maps", m, "within_5mm", "all_refs") is not None]

    # 1. depth and normal maps -----------------------------------------------------------
    ex = examples.get("depth")
    if ex and all(f"depth_{m}" in ex for m in ("sweep", "pm")):
        zg = np.asarray(ex["depth_gt"])
        fin = np.isfinite(zg)
        lo, hi = np.percentile(zg[fin], 1), np.percentile(zg[fin], 99)
        shown = [m for m in ("sweep", "pm", "pm_init_sweep") if f"depth_{m}" in ex]
        fig, axes = plt.subplots(3, len(shown) + 1, figsize=(4.6 * (len(shown) + 1), 10.5))
        axes[0, 0].imshow(ex["image"], cmap="gray", vmin=0, vmax=255)
        axes[0, 0].set_title("reference image (scene 0, view 0)")
        im = axes[1, 0].imshow(np.where(fin, zg, np.nan), cmap="magma", vmin=lo, vmax=hi)
        axes[1, 0].set_title("ground-truth depth")
        axes[2, 0].imshow(_normal_rgb(ex["normal_gt"]))
        axes[2, 0].set_title("ground-truth normals")
        for c, m in enumerate(shown, start=1):
            d = np.asarray(ex[f"depth_{m}"])
            axes[0, c].imshow(d, cmap="magma", vmin=lo, vmax=hi)
            e = np.abs(d - zg) * 1000
            ok = np.isfinite(e)
            axes[0, c].set_title(f"{_label(m)}\ndensity {ok.sum() / fin.sum():.2f}")
            ime = axes[1, c].imshow(e, cmap="inferno", vmin=0, vmax=20)
            axes[1, c].set_title(f"|error|: median {np.median(e[ok]):.1f} mm\n"
                                 f"within 5 mm: {np.sum(e[ok] <= 5) / fin.sum() * 100:.0f} % of surface")
            axes[2, c].imshow(_normal_rgb(ex[f"normal_{m}"]))
            axes[2, c].set_title("normals" + (" (plane family)" if m == "sweep" else ""))
        for ax in axes.ravel():
            ax.axis("off")
        fig.colorbar(im, ax=axes[0:2, 0].tolist(), shrink=0.5, pad=0.02).set_label("depth [m]")
        fig.colorbar(ime, ax=axes[1, 1:].tolist(), shrink=0.8, pad=0.01).set_label("|depth error| [mm]; white = none")
        fig.suptitle("Depth and normal maps: plane sweep against PatchMatch (true poses)")
        p = out / "depth_example.png"
        save(fig, p)
        written.append(p)

    # 2. depth-map methods ---------------------------------------------------------------
    if methods:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
        x = np.arange(len(methods))
        bars = [("within_5mm", "within 5 mm"), ("within_20mm", "within 20 mm"), ("density", "density"),
                ("est_over_50mm", "estimates > 5 cm off")]
        wd = 0.2
        for j, (key, lab) in enumerate(bars):
            axes[0].bar(x + (j - 1.5) * wd, [_nan(_get(summary, "depth_maps", m, key, "all_refs")) for m in methods],
                        wd, color=SERIES[j], label=lab)
        axes[0].set_xticks(x, [_label(m) for m in methods], rotation=20, ha="right")
        axes[0].set(ylabel="fraction of surface pixels (estimates for the last bar)", title="All pixels")
        axes[0].legend(fontsize=8)
        for j, part in enumerate(("ground", "boxes", "textured", "textureless")):
            axes[1].bar(x + (j - 1.5) * wd,
                        [_nan(_get(summary, "depth_maps", m, f"within_5mm_{part}", "all_refs")) for m in methods],
                        wd, color=SERIES[j], label=part)
            axes[2].bar(x + (j - 1.5) * wd,
                        [_nan(_get(summary, "depth_maps", m, f"median_abs_err_m_{part}", "all_refs")) * 1000
                         for m in methods], wd, color=SERIES[j], label=part)
        axes[1].set_xticks(x, [_label(m) for m in methods], rotation=20, ha="right")
        axes[1].set(ylabel="fraction within 5 mm", title="Within 5 mm, by region")
        axes[2].set_xticks(x, [_label(m) for m in methods], rotation=20, ha="right")
        axes[2].set(ylabel="median |error| of estimates [mm]", title="Accuracy of the estimates, by region")
        axes[1].legend(fontsize=8)
        fig.suptitle("Depth maps (medians over 4 reference views x scenes, true poses)")
        fig.subplots_adjust(bottom=0.25)
        p = out / "depth_methods.png"
        save(fig, p)
        written.append(p)

    # 3. convergence ---------------------------------------------------------------------
    its = sorted({int(r["group"][3:]) for r in summary if r["study"] == "depth_maps" and r["group"].startswith("it=")})
    traced = [m for m in methods if m != "sweep" and _get(summary, "depth_maps", f"{m}_trace", "within_5mm",
                                                          f"it={its[-1]}") is not None] if its else []
    if traced:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for i, m in enumerate(traced):
            kw = dict(color=SERIES[i + 1], marker=MARKERS[i + 1], label=_label(m))
            axes[0].plot(its, [_nan(_get(summary, "depth_maps", f"{m}_trace", "within_5mm", f"it={t}")) for t in its], **kw)
            axes[1].plot(its, [_nan(_get(summary, "depth_maps", f"{m}_trace", "median_abs_err_m", f"it={t}")) * 1000
                               for t in its], **kw)
        sw5 = _get(summary, "depth_maps", "sweep", "within_5mm", "all_refs")
        swm = _get(summary, "depth_maps", "sweep", "median_abs_err_m", "all_refs")
        if sw5 is not None:
            axes[0].axhline(sw5, color=SERIES[0], ls="--", label=LABELS["sweep"])
            axes[1].axhline(swm * 1000, color=SERIES[0], ls="--", label=LABELS["sweep"])
        axes[0].set(xlabel="iteration", ylabel="fraction of surface pixels within 5 mm", title="Convergence")
        axes[1].set(xlabel="iteration", ylabel="median |error| of estimates [mm]", yscale="log",
                    title="Accuracy of the estimates")
        axes[0].legend(fontsize=8)
        fig.suptitle("PatchMatch per iteration (iteration 0 = initial planes; medians over views x scenes)")
        p = out / "convergence.png"
        save(fig, p)
        written.append(p)

    # 4. fusion --------------------------------------------------------------------------
    runs = [r for r in RUN_LABELS if _get(summary, "fusion", r, "fscore_5mm", "min_consistent=2") is not None]
    if runs:
        taus = [1, 2, 5, 10, 20]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
        for i, rn in enumerate(runs):
            for ax, key in zip(axes[:2], ("precision", "recall")):
                ax.plot(taus, [_nan(_get(summary, "fusion", rn, f"{key}_{t}mm", "min_consistent=2")) for t in taus],
                        color=SERIES[i], marker=MARKERS[i], label=RUN_LABELS[rn])
        for ax, key in zip(axes[:2], ("Precision", "Recall")):
            ax.set(xscale="log", xlabel="tolerance τ [mm]", ylabel=key.lower(), title=f"{key} (2 agreeing views)",
                   ylim=(0, 1.02))
            ax.set_xticks(taus, [str(t) for t in taus])
        axes[0].legend(fontsize=8)
        fu = examples.get("fusion", {})
        key = next((k for k in ("pm_init_sweep_ground_truth", "pm_ground_truth") if k in fu), next(iter(fu), None))
        if key:
            P, dist = np.asarray(fu[key]["points"]), np.asarray(fu[key]["dist"]) * 1000
            o = np.argsort(dist)
            sc = axes[2].scatter(P[o, 0], P[o, 1], c=dist[o], s=0.4, cmap="inferno", vmin=0, vmax=10)
            axes[2].set_aspect("equal")
            scene = f", scene {int(fu[key]['trial'])}" if "trial" in fu[key] else ""
            axes[2].set(xlabel="x [m]", ylabel="y [m]", title=f"{RUN_LABELS.get(key, key)}\ntop view{scene}")
            fig.colorbar(sc, ax=axes[2]).set_label("distance to the true surface [mm]")
        fig.suptitle("Fused clouds of all 32 views (medians over scenes)")
        p = out / "fusion.png"
        save(fig, p)
        written.append(p)

    # 5. texture study -------------------------------------------------------------------
    levels = sorted({float(r["group"][6:]) for r in summary if r["study"] == "texture" and r["group"].startswith("noise=")})
    if levels:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        axes[0].plot(levels, [_nan(_get(summary, "texture", "scene", "textureless_fraction", f"noise={v:g}"))
                              for v in levels], color="0.3", marker="o")
        axes[0].set(xlabel="added fine texture [grey levels, std]", ylabel="fraction of surface pixels",
                    title="Textureless reference windows (7x7 std < 4)")
        for i, m in enumerate(m for m in LABELS if _get(summary, "texture", m, "within_5mm", f"noise={levels[0]:g}")
                              is not None):
            kw = dict(color=SERIES[list(LABELS).index(m)], marker=MARKERS[i], label=_label(m))
            axes[1].plot(levels, [_nan(_get(summary, "texture", m, "within_5mm", f"noise={v:g}")) for v in levels], **kw)
            axes[2].plot(levels, [_nan(_get(summary, "texture", m, "density", f"noise={v:g}")) for v in levels], **kw)
        axes[1].set(xlabel="added fine texture [grey levels, std]", ylabel="fraction within 5 mm", title="Within 5 mm")
        axes[2].set(xlabel="added fine texture [grey levels, std]", ylabel="fraction of surface pixels",
                    title="Density")
        axes[1].legend(fontsize=8)
        fig.suptitle("Texture study: same geometry, more fine texture (true poses)")
        p = out / "texture.png"
        save(fig, p)
        written.append(p)
    return written
