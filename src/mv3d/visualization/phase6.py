"""Phase 6 figures (learned features, learned stereo, training, robustness, reconstruction).

Every function reads saved experiment outputs (summaries, examples) and writes one PNG.
Colours: one fixed colour per method across all figures; disparity maps share a colour
scale per pair; error maps share one scale (0-3 px) across methods.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mv3d.visualization.style import apply_style, plt, save

METHOD_COLORS = {
    "sift": "#257de0", "orb": "#9b9b9b", "sift_lightglue": "#f47230", "sift_lightglue_corrected": "#c0392b",
    "superpoint_lightglue": "#2ca58d",
    "bm_zncc": "#b5b5b5", "sgm_census": "#257de0", "sgm_zncc": "#6aa9ec", "opencv_sgbm": "#7d7d7d",
    "patchmatch": "#8e44ad", "raft_sceneflow": "#f47230", "raft_middlebury": "#f5a36b",
    "raft_ft_frozen_encoder": "#2ca58d", "raft_ft_full": "#0b6e4f", "tiny_scratch": "#c0392b",
}
LABELS = {
    "sift": "SIFT + ratio (Phase 3)", "orb": "ORB + ratio", "sift_lightglue": "SIFT + LightGlue",
    "sift_lightglue_corrected": "SIFT + LightGlue, -0.25 px", "superpoint_lightglue": "SuperPoint + LightGlue",
    "bm_zncc": "ZNCC block matching", "sgm_census": "SGM census", "sgm_zncc": "SGM ZNCC", "opencv_sgbm": "OpenCV SGBM",
    "patchmatch": "PatchMatch (Phase 5)", "raft_sceneflow": "RAFT-Stereo pretrained",
    "raft_middlebury": "RAFT-Stereo Middlebury ckpt", "raft_ft_frozen_encoder": "RAFT-Stereo FT, frozen encoder",
    "raft_ft_full": "RAFT-Stereo FT, full", "tiny_scratch": "small net (ours, scratch)",
}
GROUP_LABELS = {"same_ring_22.5deg": "22.5", "same_ring_45deg": "45", "same_ring_67.5deg": "67.5",
                "same_ring_90deg": "90", "cross_ring": "cross\nring"}


def _c(m):
    return METHOD_COLORS.get(m.split("@")[0], "#444444")


def _l(m):
    return LABELS.get(m, m)


def _g(summ, *keys, stat="mean"):
    x = summ
    for k in keys:
        if not isinstance(x, dict) or k not in x:
            return np.nan
        x = x[k]
    return x.get(stat, np.nan) if isinstance(x, dict) else np.nan


# --------------------------------------------------------------------------- features
def matching_figure(summ: dict, sfm: dict, out: Path) -> Path:
    apply_style()
    groups = list(GROUP_LABELS)
    methods = [m for m in summ if m != "device"]
    fig, axs = plt.subplots(1, 5, figsize=(19, 3.8))
    for ax, met, title in zip(axs[:4], ["precision", "recall", "verified_correct_per_pair", "pairs_verified_fraction"],
                              ["putative precision (2 px)", "recall of GT correspondences",
                               "correct verified matches / pair", "pairs passing verification"]):
        for m in methods:
            ax.plot(range(len(groups)), [_g(summ, m, g, met, stat="median") for g in groups], "o-", color=_c(m),
                    label=_l(m))
        ax.set_xticks(range(len(groups)), [GROUP_LABELS[g] for g in groups])
        ax.set_xlabel("viewpoint change [deg]")
        ax.set_title(title)
        if met == "verified_correct_per_pair":
            ax.set_yscale("log")
    axs[0].legend(loc="lower left", fontsize=7.5)
    ax = axs[4]
    ms = list(sfm)
    x = np.arange(len(ms))
    rot = [_g(sfm, m, "all", "rotation_err_deg_median", stat="median") for m in ms]
    lo = [_g(sfm, m, "all", "rotation_err_deg_median", stat="min") for m in ms]
    hi = [_g(sfm, m, "all", "rotation_err_deg_median", stat="max") for m in ms]
    ax.bar(x, rot, color=[_c(m) for m in ms])
    ax.errorbar(x, rot, yerr=[np.subtract(rot, lo), np.subtract(hi, rot)], fmt="none", ecolor="#191919", capsize=3)
    for xi, m in zip(x, ms):
        reg = _g(sfm, m, "all", "registered_fraction", stat="min")
        ax.text(xi, 0.003, f"min reg.\n{reg:.2f}", ha="center", fontsize=7, color="white")
    short = {"sift": "SIFT\nratio", "superpoint_lightglue": "SP\n+LG", "sift_lightglue": "SIFT\n+LG",
             "sift_lightglue_corrected": "SIFT+LG\n-0.25 px"}
    ax.set_xticks(x, [short.get(m, m) for m in ms], fontsize=8)
    ax.set_title("SfM: median rotation error [deg]\n(median of 3 scenes, min-max bars)")
    fig.suptitle("Learned vs classical matching on the Phase 3 scenes (exact ground truth; the two SIFT + LightGlue "
                 "curves nearly coincide)", y=1.04)
    p = out / "matching.png"
    save(fig, p)
    return p


def match_example_figure(img_a, img_b, results: dict, out: Path, title: str) -> Path:
    """``results``: method -> (uv_a (M,2), uv_b (M,2), correct (M,) bool)."""
    apply_style()
    n = len(results)
    fig, axs = plt.subplots(n, 1, figsize=(10, 3.6 * n))
    axs = np.atleast_1d(axs)
    w = img_a.shape[1]
    canvas = np.hstack([img_a, img_b])
    for ax, (m, (ua, ub, ok)) in zip(axs, results.items()):
        ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
        for good, col in ((False, "#ec4647"), (True, "#2ca58d")):
            sel = ok == good
            for a, b in zip(ua[sel][:400], ub[sel][:400]):
                ax.plot([a[0], b[0] + w], [a[1], b[1]], "-", color=col, lw=0.4, alpha=0.7)
        ax.set_title(f"{_l(m)}: {ok.sum()} correct (green), {(~ok).sum()} wrong (red)")
        ax.axis("off")
    fig.suptitle(title)
    p = out / "match_example.png"
    save(fig, p)
    return p


# --------------------------------------------------------------------------- stereo
def stereo_examples_figure(pairs: list[dict], out: Path) -> Path:
    """``pairs``: dicts with left, gt (NaN outside valid), name, maps {method: disparity}."""
    apply_style()
    methods = list(pairs[0]["maps"])
    ncol = 2 + len(methods)
    fig, axs = plt.subplots(2 * len(pairs), ncol, figsize=(2.6 * ncol, 2.2 * 2 * len(pairs)))
    for r, pr in enumerate(pairs):
        g = pr["gt"]
        vmin, vmax = np.nanpercentile(g, 1), np.nanpercentile(g, 99)
        a0, a1 = axs[2 * r], axs[2 * r + 1]
        a0[0].imshow(pr["left"], cmap="gray")
        a0[0].set_title(pr["name"], fontsize=8)
        a0[1].imshow(g, cmap="viridis", vmin=vmin, vmax=vmax)
        a0[1].set_title("ground truth (non-occluded)", fontsize=8)
        a1[0].imshow(pr.get("texture_class", np.zeros_like(g)), cmap="tab10", vmin=-1, vmax=9, interpolation="nearest")
        a1[0].set_title("texture class (0 tex, 1 weak,\n2 uniform, 3 repeated)", fontsize=7)
        a1[1].axis("off")
        for c, m in enumerate(methods, start=2):
            d = pr["maps"][m].astype(np.float32)
            a0[c].imshow(d, cmap="viridis", vmin=vmin, vmax=vmax)
            a0[c].set_title(_l(m), fontsize=8)
            e = np.abs(d - g)
            im = a1[c].imshow(np.where(np.isnan(d) & np.isfinite(g), 3.0, e), cmap="inferno", vmin=0, vmax=3)
            ok = np.isfinite(g)
            est = ok & np.isfinite(d)
            a1[c].set_title(f"|error|: EPE {np.nanmean(e[est]):.2f} px, cov. {est.sum() / ok.sum():.2f}", fontsize=7)
        for a in list(a0) + list(a1):
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.25, label="|disparity error| [px] (missing = 3)")
    fig.suptitle("Disparity maps and absolute errors (same colour scales across methods)")
    p = out / "stereo_examples.png"
    save(fig, p)
    return p


def regions_figure(acc: dict, methods: list[str], out: Path, split: str = "test") -> Path:
    apply_style()
    regs = ["all", "textured", "weak", "uniform", "repeated", "discontinuity", "slanted", "occluded"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
    w = 0.8 / len(methods)
    x = np.arange(len(regs))
    for k, m in enumerate(methods):
        for ax, met in zip(axs, ["bad3_incl_missing", "epe", "coverage"]):
            v = [_g(acc, m, f"{split}|{r}", met) for r in regs]
            ax.bar(x + (k - len(methods) / 2 + 0.5) * w, v, w, color=_c(m), label=_l(m))
    for ax, t in zip(axs, ["bad-3 incl. missing estimates (lower is better)", "EPE of the estimates [px]",
                           "coverage (fraction with an estimate)"]):
        ax.set_xticks(x, ["all", "textured", "weak", "uniform", "repeated", "discont.", "slanted", "occluded"],
                      rotation=30, ha="right")
        ax.set_title(t)
    axs[1].set_yscale("log")
    axs[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Stereo accuracy by region ({split} split, mean over pairs; 'occluded' = no correspondence exists)")
    p = out / "stereo_regions.png"
    save(fig, p)
    return p


def finetune_figure(acc: dict, mb: dict, methods: list[str], out: Path) -> Path:
    apply_style()
    splits = ["val", "test", "test_geometry", "test_texture"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    w = 0.8 / len(methods)
    x = np.arange(len(splits) + 1)
    for k, m in enumerate(methods):
        for ax, met in zip(axs[:2], ["epe", "bad1"]):
            v = [_g(acc, m, f"{s}|all", met) for s in splits] + [_g(mb, m, "middlebury|all", met)]
            ax.bar(x + (k - len(methods) / 2 + 0.5) * w, v, w, color=_c(m), label=_l(m))
    for ax, t in zip(axs[:2], ["EPE [px] (non-occluded)", "bad-1 (fraction > 1 px)"]):
        ax.set_xticks(x, ["val\n(train\ndomain)", "test", "unseen\ngeom.", "unseen\ntexture", "Middle-\nbury"],
                      fontsize=8)
        ax.set_title(t)
    axs[0].legend(fontsize=7)
    axs[0].set_yscale("log")
    axs[2].set_title("weak, uniform and occluded pixels (test split)")
    regs = ["weak", "uniform", "occluded"]
    xr = np.arange(len(regs))
    for k, m in enumerate(methods):
        axs[2].bar(xr + (k - len(methods) / 2 + 0.5) * w, [_g(acc, m, f"test|{r}", "epe") for r in regs], w,
                   color=_c(m))
    axs[2].set_xticks(xr, regs)
    axs[2].set_ylabel("EPE [px]")
    fig.suptitle("Pretrained vs fine-tuned RAFT-Stereo vs our small network (mean over pairs)")
    p = out / "finetune.png"
    save(fig, p)
    return p


def training_figure(histories: dict, out: Path) -> Path:
    apply_style()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for name, h in histories.items():
        tr = h["history"]["train"]
        st = np.array([r["step"] for r in tr])
        loss = np.array([r["train_loss"] for r in tr])
        epe = np.array([r["train_epe"] for r in tr])
        k = max(1, len(loss) // 40)
        sm = np.convolve(loss, np.ones(k) / k, mode="valid")
        axs[0].plot(st[k - 1:], sm, color=_c(name), label=_l(name))
        axs[1].plot(st[k - 1:], np.convolve(epe, np.ones(k) / k, mode="valid"), color=_c(name))
        va = h["history"]["val"]
        axs[2].plot([v["step"] for v in va], [v["val_epe"] for v in va], "o-", color=_c(name), label=_l(name))
        b = min(va, key=lambda v: v["val_epe"])
        axs[2].plot([b["step"]], [b["val_epe"]], "*", ms=14, color=_c(name), mec="#191919")
    axs[0].set_title("training loss (sequence L1, moving average)")
    axs[1].set_title("training EPE, last iteration [px] (moving average)")
    axs[2].set_title("validation EPE [px] (60 pairs; star = selected)")
    for a in axs:
        a.set_xlabel("step")
        a.set_yscale("log")
    axs[0].legend(fontsize=8)
    fig.suptitle("Training curves as logged (MLflow / history.json); no smoothing beyond the moving average shown")
    p = out / "training_curves.png"
    save(fig, p)
    return p


def robustness_figure(rob: dict, methods: list[str], kinds: dict, out: Path, metric: str = "bad3_incl_missing") -> Path:
    apply_style()
    units = {"noise": "noise std [DN]", "motion_blur": "horizontal blur [px]", "defocus": "defocus radius [px]",
             "exposure": "right/left gain", "jpeg": "JPEG quality", "vertical_shift": "vertical shift [px]",
             "yaw_error": "yaw error [deg]", "baseline": "baseline [m]"}
    ks = list(kinds)
    fig, axs = plt.subplots(2, 4, figsize=(18, 8.2), gridspec_kw={"hspace": 0.45})
    for ax, kind in zip(axs.ravel(), ks):
        lv = kinds[kind]
        for m in methods:
            ax.plot(lv, [_g(rob, m, f"{kind}={v:g}|all", metric) for v in lv], "o-", color=_c(m), label=_l(m))
        ax.set_xlabel(units.get(kind, kind))
        ax.set_title(kind.replace("_", " "))
        if kind in ("exposure", "jpeg"):
            ax.invert_xaxis()
    axs[0, 0].set_ylabel(metric)
    axs[1, 0].set_ylabel(metric)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Robustness: {metric} (missing estimates counted as errors) vs degradation (mean over pairs)")
    p = out / "robustness.png"
    save(fig, p)
    return p


def pareto_figure(points: list[tuple[str, float, float]], out: Path, title: str) -> Path:
    """``points``: (label key 'method@device', latency_s, error)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for k, (key, t, e) in enumerate(sorted(points)):
        m, dev = key.split("@")
        ax.scatter(t, e, s=70, color=_c(m), marker="o" if dev == "cuda" else "s", edgecolor="#191919", zorder=3)
        dy = -11 if m == "raft_sceneflow" else 3  # the two RAFT points coincide; keep labels apart
        ax.annotate(f"{_l(m)} ({'GPU' if dev == 'cuda' else 'CPU'})", (t, e), fontsize=7, xytext=(5, dy),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("latency per 640x480 pair [s] (median; circles GPU, squares CPU)")
    ax.set_ylabel("bad-3 incl. missing (test split)")
    ax.set_title(title)
    p = out / "pareto.png"
    save(fig, p)
    return p


def memory_figure(rows: list[tuple[str, float]], out: Path) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[_c(r[0].split(" ")[0]) for r in rows])
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    for yi, (_, v) in zip(y, rows):
        ax.text(v, yi, f" {v:.0f}", va="center", fontsize=8)
    ax.set_xlabel("peak GPU memory allocated by PyTorch [MiB] (8151 MiB card)")
    ax.set_title("GPU memory: inference (640x480, 32 iterations) and training (batch, crop as configured)")
    p = out / "gpu_memory.png"
    save(fig, p)
    return p


# --------------------------------------------------------------------------- reconstruction
def reconstruction_figure(rec: dict, examples: dict, phase5: dict, out: Path) -> list[Path]:
    apply_style()
    taus = [1, 2, 5, 10, 20]
    runs = [r for r in rec if r != "setup"]
    fig, axs = plt.subplots(1, 3, figsize=(19, 4.4), gridspec_kw={"wspace": 0.6})
    for r in runs:
        m, pose = r.rsplit("_", 2)[0], ("SfM poses" if r.endswith("_sfm") else "true poses")
        m = r.replace("_ground_truth", "").replace("_sfm", "")
        ls = "-" if "true" in pose else "--"
        g = rec[r].get("min_consistent=2", {})
        for ax, met in zip(axs[:2], ["precision", "recall"]):
            ax.plot(taus, [g.get(f"{met}_{t}mm", {}).get("median", np.nan) for t in taus], ls, marker="o",
                    color=_c(m), label=f"{_l(m)}, {pose}")
    for k, (lab, vals) in enumerate(phase5.items()):
        for ax, met in zip(axs[:2], ["precision", "recall"]):
            ax.plot(taus, [vals.get(f"{met}_{t}mm", np.nan) for t in taus], ":", marker="^", color="#8e44ad",
                    label=lab if met == "precision" else None)
    for ax, t in zip(axs[:2], ["precision (2 agreeing views)", "recall (2 agreeing views)"]):
        ax.set_xscale("log")
        ax.set_xticks(taus, [str(t) for t in taus])
        ax.set_xlabel("tolerance [mm]")
        ax.set_title(t)
        ax.set_ylim(0, 1)
    axs[0].legend(fontsize=6.5)
    names = [r for r in runs] + list(phase5)
    f5 = [rec[r]["min_consistent=2"]["fscore_5mm"]["median"] if r in rec else phase5[r]["fscore_5mm"] for r in names]
    y = np.arange(len(names))
    cols = [_c(r.replace("_ground_truth", "").replace("_sfm", "")) if r in rec else "#8e44ad" for r in names]
    axs[2].barh(y, f5, color=cols)
    axs[2].set_yticks(y, [n.replace("_ground_truth", " (true)").replace("_sfm", " (SfM)") for n in names], fontsize=7)
    for yi, v in zip(y, f5):
        axs[2].text(v, yi, f" {v:.3f}", va="center", fontsize=7)
    axs[2].set_xlim(0, 1)
    axs[2].set_title("F-score at 5 mm (median of 2 scenes)")
    fig.suptitle("Dense reconstruction: fused clouds of 32 views (Phase 4 fusion, Phase 5 settings)")
    p1 = out / "reconstruction.png"
    save(fig, p1)
    keys = [k for k in examples if k.endswith("_ground_truth")]
    fig, axs = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.8))
    axs = np.atleast_1d(axs)
    for ax, k in zip(axs, keys):
        P, d = examples[k]["points"], examples[k]["dist"]
        o = np.argsort(P[:, 2])
        sc = ax.scatter(P[o, 0], P[o, 1], c=1000 * d[o], s=0.3, cmap="inferno", vmin=0, vmax=10)
        ax.set_aspect("equal")
        ax.set_title(f"{_l(k.replace('_ground_truth', ''))}\n(true poses, scene {int(examples[k]['trial'])})",
                     fontsize=9)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    fig.colorbar(sc, ax=axs, shrink=0.8, label="distance to the true surface [mm]")
    fig.suptitle("Fused clouds, top view, coloured by ground-truth error (1 cm subsample)")
    p2 = out / "reconstruction_clouds.png"
    save(fig, p2)
    return [p1, p2]


def failure_figure(cases: list[dict], out: Path) -> Path:
    apply_style()
    fig, axs = plt.subplots(len(cases), 4, figsize=(15, 3.2 * len(cases)))
    axs = np.atleast_2d(axs)
    for a, c in zip(axs, cases):
        g = c["gt"]
        vmin, vmax = np.nanpercentile(g, 1), np.nanpercentile(g, 99)
        a[0].imshow(c["left"], cmap="gray")
        a[0].set_title(c["title"], fontsize=8)
        a[1].imshow(g, cmap="viridis", vmin=vmin, vmax=vmax)
        a[1].set_title("ground truth", fontsize=8)
        a[2].imshow(c["pred"], cmap="viridis", vmin=vmin, vmax=vmax)
        a[2].set_title(c["method"], fontsize=8)
        im = a[3].imshow(np.abs(c["pred"] - g), cmap="inferno", vmin=0, vmax=10)
        a[3].set_title(c["caption"], fontsize=8)
        for x in a:
            x.set_xticks([])
            x.set_yticks([])
            x.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.5, label="|error| [px]")
    fig.suptitle("Failure cases (largest errors)")
    p = out / "failure_cases.png"
    save(fig, p)
    return p
