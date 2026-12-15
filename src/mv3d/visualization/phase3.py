"""Figures for the Phase 3 image-based experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mv3d.visualization.style import apply_style, plt, save

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e6bd8"]
MARKERS = ["o", "s", "^", "D", "v"]



E_LABELS = {"sift": "SIFT", "orb": "ORB", "sift_no_offset_correction": "SIFT\nno offset\ncorrection",
            "sift_min_views_3": "SIFT\nmin views 3", "sift_sensor_noise_8": "SIFT\nnoise 8 DN"}

def _get(summary, study, variant, metric, group="", stat="median"):
    for r in summary:
        if r["study"] == study and r["variant"] == variant and r["metric"] == metric and r["group"] == group:
            return r[stat]
    return None


def _nan(x):
    return np.nan if x is None else x


def make_phase3_figures(summary: list[dict], example: dict | None, out_dir) -> list[Path]:
    apply_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    labels = {"sift": "SIFT (offset corrected)", "sift_no_offset_correction": "SIFT (raw OpenCV positions)",
              "orb": "ORB"}

    # 1. Matching precision / counts vs viewpoint change ------------------------------
    m_rows = [r for r in summary if r["study"] == "matching" and "|ratio=0.8" in r["group"]]
    if m_rows:
        groups = []
        for r in m_rows:
            g = r["group"].split("|")[0]
            if g not in groups:
                groups.append(g)
        groups.sort(key=lambda g: (g == "cross_ring", float(g.split("_")[-1][:-3]) if g != "cross_ring" else 0))
        variants = [v for v in labels if any(r["variant"] == v for r in m_rows)]
        x = np.arange(len(groups))
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        for i, v in enumerate(variants):
            for ax, metric, ls in ((axes[0], "putative_precision", "--"), (axes[0], "verified_precision", "-"),
                                   (axes[1], "verified_correct_per_pair", "-"),
                                   (axes[2], "pairs_verified_fraction", "-")):
                y = [_nan(_get(summary, "matching", v, metric, f"{g}|ratio=0.8")) for g in groups]
                lab = labels[v] + (" - putative" if metric == "putative_precision" else
                                   " - verified" if metric == "verified_precision" else "")
                ax.plot(x, y, color=SERIES[i], marker=MARKERS[i], ls=ls, lw=1.8, ms=6, label=lab)
        tick = [g.replace("same_ring_", "").replace("deg", " deg").replace("cross_ring", "other ring\n(11 deg)")
                for g in groups]
        for ax in axes:
            ax.set_xticks(x, tick, fontsize=9)
            ax.set_xlabel("viewpoint change between the two images")
        axes[0].set(ylabel="match precision (error <= 2 px)", title="Precision (ratio test 0.8)", ylim=(0, 1.02))
        axes[1].set(ylabel="correct verified matches per pair", title="Correct verified matches")
        axes[2].set(ylabel="fraction of pairs verified (>= 15 inliers)", title="Pairs accepted", ylim=(0, 1.02))
        axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
        axes[1].legend([labels[v] for v in variants], fontsize=8)
        fig.suptitle("Feature matching on rendered images vs viewpoint change (median of 3 scenes)")
        p = out / "matching.png"
        save(fig, p)
        written.append(p)

        # 2. Localisation bias -----------------------------------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        sv = [v for v in ("sift_no_offset_correction", "sift", "orb") if v in variants]
        g0 = groups[0]
        w = 0.38
        for i, v in enumerate(sv):
            mu = [_nan(_get(summary, "matching", v, f"residual_mean_{c}_px", f"{g0}|ratio=0.8")) for c in "uv"]
            rm = [_nan(_get(summary, "matching", v, f"residual_rms_{c}_px", f"{g0}|ratio=0.8")) for c in "uv"]
            axes[0].bar(np.arange(2) + (i - (len(sv) - 1) / 2) * w / len(sv) * 2, mu, w * 2 / len(sv),
                        color=SERIES[i], label=labels[v])
            axes[1].bar(np.arange(2) + (i - (len(sv) - 1) / 2) * w / len(sv) * 2, rm, w * 2 / len(sv),
                        color=SERIES[i], label=labels[v])
        for ax, t in zip(axes, ("mean residual (bias) [px]", "RMS residual per coordinate [px]")):
            ax.set_xticks([0, 1], ["u", "v"])
            ax.set_ylabel(t)
            ax.axhline(0, color="#555555", lw=0.8)
            ax.legend(fontsize=8)
        fig.suptitle(f"Keypoint position minus exact transfer, correct verified matches ({g0.replace('_', ' ')})")
        p = out / "localisation.png"
        save(fig, p)
        written.append(p)

    # 3. End-to-end variants ------------------------------------------------------------
    e_variants = []
    for r in summary:
        if r["study"] == "end_to_end" and r["variant"] not in e_variants and "self_calibration" not in r["variant"]:
            e_variants.append(r["variant"])
    if e_variants:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
        specs = [("rotation_err_deg_median", 1.0, "median rotation error [deg]"),
                 ("center_err_m_median", 1e3, "median camera-centre error [mm]"),
                 ("surface_dist_m_median", 1e3, "median point-to-surface distance [mm]"),
                 ("surface_dist_m_p90", 1e3, "90th percentile point-to-surface [mm]"),
                 ("num_points", 1.0, "reconstructed points"),
                 ("time_total_s", 1.0, "total run time [s]")]
        for ax, (metric, scale, label) in zip(axes.ravel(), specs):
            vals = [_nan(_get(summary, "end_to_end", v, metric)) * scale for v in e_variants]
            ax.bar(range(len(e_variants)), vals, color=[SERIES[i % 5] for i in range(len(e_variants))])
            ax.set_xticks(range(len(e_variants)), [E_LABELS.get(v, v) for v in e_variants],
                          fontsize=8)
            ax.set_ylabel(label)
        fig.suptitle("End-to-end image-based SfM (32 rendered views; medians of 3 scenes)")
        fig.subplots_adjust(hspace=0.6)
        p = out / "end_to_end.png"
        save(fig, p)
        written.append(p)

    # 4. Example reconstruction -----------------------------------------------------------
    if example is not None:
        P, d = np.asarray(example["points"]), np.asarray(example["surface_dist"]) * 1e3
        Cg, Ce = np.asarray(example["centers_gt"]), np.asarray(example["centers_est"])
        fig = plt.figure(figsize=(18, 5.2))
        gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.2, 1.0, 0.9], wspace=0.25)
        ax0 = fig.add_subplot(gs[0])
        ax0.imshow(example["image"], cmap="gray", vmin=0, vmax=255)
        ax0.set_title("rendered input (view 0 of 32)")
        ax0.axis("off")
        near = np.all(np.abs(P[:, :2]) < 2.2, axis=1) & (np.abs(P[:, 2]) < 1.5)
        ax1 = fig.add_subplot(gs[1], projection="3d")
        sc = ax1.scatter(P[near, 0], P[near, 1], P[near, 2], c=np.clip(d[near], 0, 10), cmap="viridis", s=1.5,
                         vmin=0, vmax=10)
        ax1.view_init(elev=30, azim=-60)
        ax1.set(xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]", title="points (scene region), colour = error")
        ax1.set_box_aspect((1, 1, 0.55))
        cb = fig.colorbar(sc, ax=ax1, shrink=0.6, pad=0.2)
        cb.set_label("distance to true surface [mm], clipped at 10")
        ax2 = fig.add_subplot(gs[2])
        ax2.scatter(P[near, 0], P[near, 1], c=np.clip(d[near], 0, 10), cmap="viridis", s=1, vmin=0, vmax=10)
        ax2.scatter(Cg[:, 0], Cg[:, 1], marker="o", s=36, facecolors="none", edgecolors="#ec4647", label="true cameras")
        ax2.scatter(Ce[:, 0], Ce[:, 1], marker="x", s=18, color="#257de0", label="estimated cameras")
        ax2.set_aspect("equal")
        ax2.set(xlabel="X [m]", ylabel="Y [m]", title="top view")
        ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        ax3 = fig.add_subplot(gs[3])
        bins = np.logspace(-2, 3, 51)
        ax3.hist(np.clip(d, bins[0], bins[-1]), bins=bins, color="#257de0")
        ax3.set_xscale("log")
        for q, ls in ((50, "-"), (90, "--")):
            ax3.axvline(np.percentile(d, q), color="#f47230", ls=ls, lw=1.5, label=f"{q}th percentile")
        ax3.set(xlabel="distance to true surface [mm]", ylabel="points", title=f"all {d.size} points")
        ax3.legend(fontsize=8)
        fig.suptitle("Image-based reconstruction (SIFT, scene 0), aligned to ground truth by Sim(3)")
        p = out / "reconstruction_example.png"
        save(fig, p)
        written.append(p)
    return written
