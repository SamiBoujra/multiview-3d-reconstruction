"""Generate the README / Phase 6.5 report figures from the demo bundle (genuine project outputs only).

Every image is drawn from data in the demo bundle (``scripts/build_demo_bundle.py``), which holds the
saved experiment results and the clouds, maps and matches recomputed from the recorded seeds. Nothing
is simulated. The numbers printed in titles are read from the same saved records the reports cite.

    python scripts/make_readme_assets.py [--bundle demo/bundle] [--out docs/figures/phase6_5]
                                         [--screenshots DIR]   # app screenshots (python -m mv3d.app --screenshots)

Outputs (kept small for the repository):
    hero_orbit.gif           orbit around the fused RAFT-Stereo-FT cloud of scene 4000 (+ cameras)
    sparse_vs_dense.png      sparse SfM points vs fused dense cloud, same scene and viewpoint
    stereo_comparison.png    one synthetic test pair: input, ground truth, classical and learned disparity
    matching_comparison.png  SIFT / ORB / SIFT+LightGlue / SuperPoint+LightGlue on one pair
    pareto.png               accuracy vs latency per device (synthetic test split, 640x480)
    training_curves.png      loss, validation EPE and learning rate of the three training runs
    robustness.png           EPE vs degradation level (noise, vertical misalignment, motion blur)
    app_*.png                application pages, downscaled (only with --screenshots)

Needs: matplotlib, pillow, pyvista (off-screen rendering; the gui extra).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mv3d.app.results import tables as T  # noqa: E402
from mv3d.app.results.bundle import DemoBundle, locate_bundle  # noqa: E402
from mv3d.app.results.catalog import METHODS, method_color, method_label, short_label  # noqa: E402

BG = "#1f2430"


def _centres(R, t):
    return np.einsum("vji,vj->vi", R, -t)


def _frustum_lines(K, R, t, w, h, scale):
    """Line segments (N, 2, 3) of camera frustums in world coordinates."""
    Kinv = np.linalg.inv(K)
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ Kinv.T * scale
    segs = []
    for Rv, tv in zip(R, t):
        C = -Rv.T @ tv
        W = corners @ Rv + C  # x_world = R^T x_cam + C
        for k in range(4):
            segs += [(C, W[k]), (W[k], W[(k + 1) % 4])]
    return np.array(segs)


def _plotter(size):
    import pyvista as pv

    pv.OFF_SCREEN = True
    p = pv.Plotter(off_screen=True, window_size=list(size))
    p.set_background(BG)
    return p


def _add_cloud(p, P, grey, point_size=2.0):
    import pyvista as pv

    pc = pv.PolyData(np.asarray(P, np.float64))
    g = np.asarray(grey, np.float32)
    g = (g - np.nanmin(g)) / max(float(np.nanmax(g) - np.nanmin(g)), 1e-9)
    pc["rgb"] = (np.repeat(g[:, None], 3, 1) * 235 + 20).astype(np.uint8)
    p.add_mesh(pc, scalars="rgb", rgb=True, point_size=point_size, render_points_as_spheres=False)


def _add_cameras(p, K, R, t, w, h, color, scale=0.22):
    import pyvista as pv

    segs = _frustum_lines(K, R, t, w, h, scale)
    pts = segs.reshape(-1, 3)
    lines = np.hstack([np.full((len(segs), 1), 2), np.arange(2 * len(segs)).reshape(-1, 2)]).ravel()
    p.add_mesh(pv.PolyData(pts, lines=lines), color=color, line_width=1.5)


def _set_view(p, centre, radius, azim_deg, elev_deg=28.0):
    a, e = math.radians(azim_deg), math.radians(elev_deg)
    eye = centre + radius * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    p.camera_position = [tuple(eye), tuple(centre), (0, 0, 1)]
    p.reset_camera_clipping_range()
    p.render()


def hero_gif(b: DemoBundle, out: Path, frames: int = 36, size=(560, 360)):
    from PIL import Image

    key = "4000__raft_ft_full__ground_truth"
    c, (meta, a) = b.cloud(key), b.scene(4000)
    P = c["points"]
    centre = np.median(P, 0)
    p = _plotter(size)
    _add_cloud(p, P, c["grey"], 2.0)
    _add_cameras(p, a["K"], a["R_gt"], a["t_gt"], meta["width"], meta["height"], "#4fc3f7")
    p.add_text("RAFT-Stereo (fine-tuned here): depth maps fused over 32 views, synthetic scene 4000",
               font_size=8, color="white", position="upper_left")
    p.show(auto_close=False)  # first render: later camera changes are then honoured
    imgs = []
    for k in range(frames):
        _set_view(p, centre, 9.0, 360.0 * k / frames)
        imgs.append(Image.fromarray(p.screenshot(return_img=True)).convert("RGB"))
    p.close()
    pal = imgs[0].quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    q[0].save(out / "hero_orbit.gif", save_all=True, append_images=q[1:], duration=110, loop=0, optimize=True)


def sparse_vs_dense(b: DemoBundle, out: Path, size=(560, 420)):
    from PIL import Image, ImageDraw

    meta, a = b.scene(4000)
    recs = T.dense_records({"phase6_reconstruction": b.records("phase6_reconstruction")})
    f5 = {r["method"]: r for r in T.dense_table(recs, 5, "sfm") if r["scene"] == 4000}
    panels = []
    for key, title in (("4000__sparse_sfm__sfm", "sparse SfM (our pipeline): {n:,} points"),
                       ("4000__raft_ft_full__sfm", "dense: RAFT-Stereo FT depth fused over 32 views, SfM poses\n"
                                                    "{n:,} points; F@5 mm = {f:.3f}")):
        c = b.cloud(key)
        idx = next(x for x in b.clouds_index if x["key"] == key)
        p = _plotter(size)
        _add_cloud(p, c["points"], c["grey"], 4.0 if "sparse" in key else 2.0)
        _add_cameras(p, a["K"], a["R_sfm"][a["registered"]], a["t_sfm"][a["registered"]], meta["width"],
                     meta["height"], "#ffb74d")
        _set_view(p, np.median(b.cloud("4000__raft_ft_full__sfm")["points"], 0), 8.5, 35.0)
        im = Image.fromarray(p.screenshot(return_img=True)).convert("RGB")
        p.close()
        d = ImageDraw.Draw(im)
        f = f5.get("raft_ft_full", {}).get("fscore", math.nan)
        d.multiline_text((10, 8), title.format(n=idx["points_source"], f=f), fill=(255, 255, 255))
        panels.append(im)
    W = sum(p.width for p in panels)
    canvas = Image.new("RGB", (W, size[1]), BG)
    x = 0
    for im in panels:
        canvas.paste(im, (x, 0))
        x += im.width
    canvas.save(out / "sparse_vs_dense.png", optimize=True)


def stereo_comparison(b: DemoBundle, out: Path):
    import matplotlib.pyplot as plt

    pid = "test/s800000_r0.npz"
    arr = b.stereo_pair(pid)
    meta = next(p for p in b.stereo_pairs if p["id"] == pid)
    gt = arr["disparity"]
    lo, hi = np.nanpercentile(gt, [1, 99])
    methods = ["sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full", "tiny_scratch"]
    cm = plt.get_cmap("turbo").with_extremes(bad="#3b4252")
    fig, axs = plt.subplots(1, 2 + len(methods), figsize=(16, 2.6))
    axs[0].imshow(arr["left"], cmap="gray")
    axs[0].set_title("left image (input)", fontsize=9)
    axs[1].imshow(gt, cmap=cm, vmin=lo, vmax=hi)
    axs[1].set_title("ground truth", fontsize=9)
    for ax, m in zip(axs[2:], methods):
        d = b.stereo_prediction(m, pid)
        ax.imshow(np.where(arr["valid"] | np.isfinite(d), d, np.nan), cmap=cm, vmin=lo, vmax=hi)
        r = meta["metrics"][m]["all"]
        ax.set_title(f"{short_label(m)} ({METHODS[m].family})\nEPE {r['epe']:.3f} px, >3 px|miss "
                     f"{100 * r['bad3_incl_missing']:.1f} %", fontsize=8.5, color=method_color(m))
    for ax in axs:
        ax.set_axis_off()
    fig.suptitle(f"Two-view stereo on one synthetic test pair ({pid}, 640x480, max disparity "
                 f"{meta['meta'].get('disparity_max_px', float('nan')):.0f} px); per-pair values from the saved "
                 "Phase 6 benchmark; one colour scale for all disparity maps", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "stereo_comparison.png", dpi=110)
    plt.close(fig)


def matching_comparison(b: DemoBundle, out: Path):
    import matplotlib.pyplot as plt

    z = b.npz("matching/pair.npz")
    info = b.json("matching/pair.json")
    I, J = z["image_i"], z["image_j"]
    H, W = I.shape
    fig, axs = plt.subplots(2, 2, figsize=(13, 5.2))
    for ax, m in zip(axs.ravel(), ["sift", "orb", "sift_lightglue", "superpoint_lightglue"]):
        kp_i, kp_j, mm = z[f"{m}::kp_i"], z[f"{m}::kp_j"], z[f"{m}::matches"]
        inl, cor = z[f"{m}::inliers"].astype(bool), z[f"{m}::correct"].astype(bool)
        ax.imshow(np.hstack([I, J]), cmap="gray")
        for k in np.flatnonzero(inl)[:: max(1, int(inl.sum()) // 150)]:
            a, c = kp_i[mm[k, 0]], kp_j[mm[k, 1]]
            ax.plot([a[0], c[0] + W], [a[1], c[1]], lw=0.5, color="#43a047" if cor[k] else "#e53935")
        note = "\n(pretrained authors' weights; not trained in this project)" if "lightglue" in m else ""
        ax.set_title(f"{method_label(m)}: {len(mm)} putative, {int(inl.sum())} verified, "
                     f"{int((inl & cor).sum())} verified and correct" + note, fontsize=8.5)
        ax.set_axis_off()
    fig.suptitle(f"Scene {info['scene_seed']}, views {info['views']} ({info['angle_deg']:.0f} deg apart); "
                 "lines: verified matches (subsampled), green = within 2 px of the exact transfer", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "matching_comparison.png", dpi=100)
    plt.close(fig)


def pareto(b: DemoBundle, out: Path):
    import matplotlib.pyplot as plt

    s = b.summary("phase6_stereo")
    acc = {r["method"]: r for r in T.stereo_accuracy(s, "test", "all")}
    tim = T.timing(s)
    hw = b.hardware
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for dev, marker in (("cpu", "o"), ("cuda", "^")):
        pts = [(t["latency_median_s"], acc[t["method"]]["bad3_incl_missing"], t["method"]) for t in tim
               if t["device"] == dev and t["method"] in acc]
        for x, y, m in pts:
            ax.scatter(x, y, marker=marker, s=48, color=method_color(m), edgecolor="k", lw=0.5, zorder=3)
            ax.annotate(f"{short_label(m)} ({'GPU' if dev == 'cuda' else 'CPU'})", (x, y), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")
        front = [pts[i] for i in T.pareto_front([(x, y) for x, y, _ in pts])]
        ax.step([p[0] for p in front], [p[1] for p in front], where="post", ls="--", lw=1,
                color="#26a69a" if dev == "cuda" else "#555", label=f"Pareto front, {'GPU' if dev == 'cuda' else 'CPU'} only")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("latency per 640x480 pair, median [s] (log)")
    ax.set_ylabel("bad-3 incl. missing, synthetic test (120 pairs)")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3, which="both")
    ax.set_title(f"CPU: {hw.get('cpu', '?')}   GPU: {hw.get('gpu', '?')} (torch {hw.get('torch', '?')})\n"
                 "CPU and GPU timings are not equivalent; fronts are computed per device", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=110)
    plt.close(fig)


def training_curves(b: DemoBundle, out: Path):
    import matplotlib.pyplot as plt

    runs = b.training_runs()
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for r, h in runs.items():
        tr, va = h["history"]["train"], h["history"]["val"]
        c = method_color(r)
        st = [e["step"] for e in tr]
        loss = np.asarray([e["train_loss"] for e in tr], float)
        k = 10  # moving average over 10 logged points (100 steps) for legibility; raw curves in the app
        sm = np.convolve(loss, np.ones(k) / k, mode="valid")
        axs[0].plot(st[k - 1:], sm, color=c, lw=1.2, label=method_label(r))
        vs, ve = [e["step"] for e in va], [e["val_epe"] for e in va]
        axs[1].plot(vs, ve, "o-", color=c, ms=3)
        j = int(np.nanargmin(ve))
        axs[1].scatter([vs[j]], [ve[j]], s=110, facecolor="none", edgecolor=c, lw=2)
        axs[2].plot(st, [e["lr"] for e in tr], color=c, lw=1.2)
    axs[0].set_title("training loss (moving average of 100 steps)", fontsize=9)
    axs[1].set_title("validation EPE [px], 60 val pairs; circle = best.pth", fontsize=9)
    axs[2].set_title("learning rate (one-cycle; both RAFT runs share one schedule)", fontsize=9)
    for ax in axs:
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=7)
    fig.suptitle("The three training runs of this project (4000 steps each, RTX 5070 Laptop); "
                 "from training/<run>/history.json", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=110)
    plt.close(fig)


def robustness(b: DemoBundle, out: Path):
    import matplotlib.pyplot as plt

    rows = T.robustness(b.summary("phase6_stereo"))
    methods = ["sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full", "tiny_scratch"]
    panels = [("noise", "sensor noise sigma [DN]"), ("vertical_shift", "vertical misalignment [px]"),
              ("motion_blur", "motion blur length [px]")]
    fig, axs = plt.subplots(1, len(panels), figsize=(13, 3.5))
    for ax, (kind, xl) in zip(axs, panels):
        for m in methods:
            pts = sorted((r["level"], r["epe"], r["pairs"]) for r in rows if r["method"] == m and r["degradation"] == kind)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color=method_color(m),
                        label=short_label(m))
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("EPE [px]")
        ax.grid(alpha=0.3, which="both")
    n = sorted({r["pairs"] for r in rows if r["degradation"] != "baseline"})
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Saved Phase 6 degradation study: mean EPE over {'/'.join(map(str, n))} synthetic test pairs per "
                 "level (other degradations and failure regions in the app's Robustness lab)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=110)
    plt.close(fig)


def screenshots(src: Path, out: Path, width: int = 1400):
    from PIL import Image

    for p in sorted(src.glob("app_*.png")):
        im = Image.open(p).convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(
            out / p.name, optimize=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--out", default=str(REPO / "docs" / "figures" / "phase6_5"))
    ap.add_argument("--screenshots", default=None, help="folder written by python -m mv3d.app --screenshots")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    root = locate_bundle(args.bundle)
    if root is None:
        print("no demo bundle; run scripts/build_demo_bundle.py first", file=sys.stderr)
        return 1
    b = DemoBundle(root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"hero": hero_gif, "sparse_dense": sparse_vs_dense, "stereo": stereo_comparison,
            "matching": matching_comparison, "pareto": pareto, "training": training_curves,
            "robustness": robustness}
    for name, fn in jobs.items():
        if args.only is None or name in args.only:
            fn(b, out)
            print(f"  {name}: ok")
    if args.screenshots:
        screenshots(Path(args.screenshots), out)
        print("  screenshots: ok")
    for p in sorted(out.iterdir()):
        print(f"  {p.name:28s} {p.stat().st_size / 1024:8.0f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
