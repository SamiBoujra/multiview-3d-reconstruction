"""Tab 5 - two-view stereo and dense depth: the model comparison workspace."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QSplitter,
                               QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from mv3d.app.live.common import checkpoint_status
from mv3d.app.results import tables as T
from mv3d.app.results.catalog import METHODS, METRICS, PARAMETERS, method_label, short_label

from .. import style
from ..base import LabTab
from ..runner import JobRunner
from ..widgets import JobPanel, MetricTable, PlotCanvas, SourceLabel, heading

DEFAULT = ("sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full")
PAIR_COLS = ["method", "family", "views", "coverage", "epe", "median_err", "bad1", "bad2", "bad3",
             "bad3_incl_missing", "depth_mae_m", "depth_absrel", "time_s"]


class StereoTab(LabTab):
    title = "5  Stereo & depth"

    def build(self):
        b = self.ctx.bundle
        self.outer.addWidget(heading(
            "Stereo and dense depth estimation",
            "Every method sees the same rectified pair; disparity and error maps share one colour scale per "
            "pair. All methods here are two-view (1 source image); PatchMatch is the Phase 5 multi-view "
            "method run with a single source. Click any image to inspect a pixel."))
        if b is None or not b.has("stereo/pairs.json"):
            self.missing("The demo bundle has no stereo pairs (python scripts/build_demo_bundle.py).")
            return
        self.pairs = {p["id"]: p for p in b.stereo_pairs}
        self.live_results: dict[str, dict] = {}
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Pair")
        gl = QVBoxLayout(g)
        self.pair = QComboBox()
        for p in b.stereo_pairs:
            self.pair.addItem(f"{p['id']}  [{p['kind']}]", p["id"])
        gl.addWidget(self.pair)
        self.pair_info = QLabel()
        self.pair_info.setObjectName("source")
        self.pair_info.setWordWrap(True)
        gl.addWidget(self.pair_info)
        ll.addWidget(g)
        g = QGroupBox("Methods (up to 4 shown)")
        gl = QVBoxLayout(g)
        self.checks: dict[str, QCheckBox] = {}
        for m in ("bm_zncc", "sgm_zncc", "sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow",
                  "raft_middlebury", "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch"):
            c = QCheckBox(method_label(m))
            c.setChecked(m in DEFAULT)
            c.setToolTip(f"{METHODS[m].family}, {METHODS[m].views}; {METHODS[m].training}")
            c.toggled.connect(self.redraw)
            self.checks[m] = c
            gl.addWidget(c)
        ll.addWidget(g)
        g = QGroupBox("Display")
        gl = QVBoxLayout(g)
        self.err_max = QComboBox()
        for v in ("1", "2", "3", "5", "10"):
            self.err_max.addItem(f"error scale 0–{v} px", float(v))
        self.err_max.setCurrentIndex(3)
        self.err_max.currentIndexChanged.connect(self.redraw)
        gl.addWidget(self.err_max)
        self.show_live = QCheckBox("show live results (if run)")
        self.show_live.setChecked(True)
        self.show_live.toggled.connect(self.redraw)
        gl.addWidget(self.show_live)
        ll.addWidget(g)
        g = QGroupBox("Live inference")
        gl = QVBoxLayout(g)
        self.runner = JobRunner(self)
        self.job = JobPanel(self.runner, "Run checked methods")
        gl.addWidget(self.job)
        self.live_note = QLabel()
        self.live_note.setObjectName("source")
        self.live_note.setWordWrap(True)
        gl.addWidget(self.live_note)
        ll.addWidget(g)
        self.inspect = QLabel("Click an image to inspect a pixel.")
        self.inspect.setObjectName("source")
        self.inspect.setWordWrap(True)
        self.inspect.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.inspect)
        ll.addStretch(1)
        left.setMinimumWidth(270)
        left.setMaximumWidth(330)
        split.addWidget(left)
        right = QSplitter(Qt.Vertical)
        self.canvas = PlotCanvas(figsize=(10, 7))
        self.canvas.canvas.mpl_connect("button_press_event", self.on_click)
        right.addWidget(self.canvas)
        tabs = QTabWidget()
        self.t_pair = MetricTable(export_name="stereo_pair_metrics.csv")
        self.region = QComboBox()
        for r in T.REGIONS:
            self.region.addItem(r)
        self.region.currentIndexChanged.connect(self.fill_pair_table)
        wp = QWidget()
        wl = QVBoxLayout(wp)
        rl = QHBoxLayout()
        rl.addWidget(QLabel("Region:"))
        rl.addWidget(self.region)
        rl.addStretch(1)
        wl.addLayout(rl)
        wl.addWidget(self.t_pair)
        tabs.addTab(wp, "This pair")
        self.t_bench = MetricTable(export_name="stereo_benchmark.csv")
        self.split_cb = QComboBox()
        for s in T.STEREO_SPLITS:
            self.split_cb.addItem(s)
        self.split_cb.setCurrentText("test")
        self.region_b = QComboBox()
        for r in T.REGIONS:
            self.region_b.addItem(r)
        self.split_cb.currentIndexChanged.connect(self.fill_bench)
        self.region_b.currentIndexChanged.connect(self.fill_bench)
        wb = QWidget()
        wl = QVBoxLayout(wb)
        rl = QHBoxLayout()
        rl.addWidget(QLabel("Split:"))
        rl.addWidget(self.split_cb)
        rl.addWidget(QLabel("Region:"))
        rl.addWidget(self.region_b)
        rl.addStretch(1)
        wl.addLayout(rl)
        wl.addWidget(self.t_bench)
        tabs.addTab(wb, "Benchmark (all pairs)")
        self.t_models = MetricTable(export_name="stereo_models.csv")
        tabs.addTab(self.t_models, "Models, latency, memory")
        self.t_live = MetricTable(export_name="stereo_live_vs_cached.csv")
        tabs.addTab(self.t_live, "Live vs cached")
        defs = QTextBrowser()
        defs.setHtml("<h3>Metric definitions</h3>" + "".join(f"<p><b>{k}</b>: {v}</p>" for k, v in METRICS.items())
                     + "<p><b>Masks</b>: metrics use pixels with valid ground truth (visible in both views). "
                       "<i>Occluded</i> pixels (visible only in the left image) are a separate region. A missing "
                       "prediction (NaN; classical left-right check, uniqueness) lowers coverage and counts as an "
                       "error only in bad-3 incl. missing.</p>")
        tabs.addTab(defs, "Metric definitions")
        right.addWidget(tabs)
        right.setSizes([620, 300])
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        self.pair.currentIndexChanged.connect(self.on_pair)
        self.job.run_btn.clicked.connect(self.run_live)
        self.runner.finished.connect(self.on_live)
        self.job.setEnabled(self.ctx.live)
        if not self.ctx.live:
            self.live_note.setText("Demo mode: live inference is disabled (start with --mode live).")
        self.fill_bench()
        self.fill_models()
        self.on_pair()

    # ------------------------------------------------------------------ data
    def pid(self) -> str:
        return self.pair.currentData()

    def selected(self) -> list[str]:
        ms = [m for m, c in self.checks.items() if c.isChecked()]
        avail = set(self.ctx.bundle.stereo_methods_for(self.pid()))
        live = set(self.live_results.get(self.pid(), {})) if self.show_live.isChecked() else set()
        return [m for m in ms if m in avail or m in live][:4]

    def prediction(self, m: str):
        lr = self.live_results.get(self.pid(), {})
        if self.show_live.isChecked() and m in lr:
            return lr[m]["disparity"], "LIVE"
        d = self.ctx.bundle.stereo_prediction(m, self.pid())
        return d, "CACHED"

    def on_pair(self):
        p = self.pairs[self.pid()]
        self.arr = self.ctx.bundle.stereo_pair(self.pid())
        meta = p["meta"]
        self.fB = meta["focal_px"] * meta["baseline_m"]
        avail = self.ctx.bundle.stereo_methods_for(self.pid())
        self.pair_info.setText(
            f"split <b>{p['split']}</b> (pair {p['index']}), scene seed {p['scene_seed']}, rig {p['rig_index']}, "
            f"family {p['family']}; f = {meta['focal_px']:.1f} px, B = {meta['baseline_m'] * 100:.1f} cm, "
            f"distance {meta['distance_m']:.2f} m, max disparity {meta['disparity_max_px']:.1f} px. "
            f"Saved predictions: {len(avail)} methods.")
        for m, c in self.checks.items():
            c.setEnabled(m in avail or m in self.live_results.get(self.pid(), {}) or self.ctx.live)
        self.fill_pair_table()
        self.redraw()

    # ------------------------------------------------------------------ drawing
    def redraw(self):
        if not hasattr(self, "arr"):
            return
        a = self.arr
        gt = a["disparity"]
        fig = self.canvas.clear()
        ms = self.selected()
        cols = 1 + len(ms)
        # column 0: inputs; one column per method. Rows: disparity, |error|, failures, histogram.
        gs = fig.add_gridspec(4, cols, height_ratios=[1, 1, 1, 0.7], left=0.005, right=0.995, top=0.90,
                              bottom=0.05, wspace=0.04, hspace=0.22)
        lo, hi = np.nanpercentile(gt, [1, 99])
        emax = float(self.err_max.currentData())
        self.axes = {}
        mask = np.zeros(a["valid"].shape + (3,), np.float32) + 0.15
        mask[a["valid"]] = (0.55, 0.75, 0.55)
        mask[a["occluded"]] = (0.9, 0.55, 0.2)
        ims = [(a["left"], "left (reference)", "gray", None), (gt, "ground-truth disparity", style.DISP_CMAP, (lo, hi)),
               (a["right"], "right", "gray", None), (mask, "valid (green) / occluded (orange)", None, None)]
        for k, (img, title, cmap, cl) in enumerate(ims):
            ax = fig.add_subplot(gs[k, 0])
            ax.imshow(img, cmap=cmap, vmin=cl[0] if cl else None, vmax=cl[1] if cl else None)
            ax.set_title(title, fontsize=7.5)
            ax.set_axis_off()
            self.axes[ax] = ("input", title)
        cm_d = __import__("matplotlib").colormaps[style.DISP_CMAP].with_extremes(bad="#3b4252")
        cm_e = __import__("matplotlib").colormaps[style.ERROR_CMAP].with_extremes(bad="#7fa7d9")
        for c, m in enumerate(ms, start=1):
            d, src = self.prediction(m)
            if d is None:
                continue
            err = np.abs(d - gt)
            valid = a["valid"]
            est = valid & np.isfinite(d)
            epe = float(np.nanmean(err[est])) if est.any() else math.nan
            cov = est.sum() / max(valid.sum(), 1)
            b3m = ((err[est] > 3).sum() + (valid.sum() - est.sum())) / max(valid.sum(), 1)
            ax = fig.add_subplot(gs[0, c])
            ax.imshow(np.where(valid | np.isfinite(d), d, np.nan), cmap=cm_d, vmin=lo, vmax=hi)
            ax.set_title(f"{short_label(m)} [{src}]\nEPE {epe:.3f} px · cov {cov:.3f}\n>3 px or missing {b3m:.3f}",
                         fontsize=7.5, color=style.LIVE if src == "LIVE" else "black")
            ax.set_axis_off()
            self.axes[ax] = ("pred", m)
            ax = fig.add_subplot(gs[1, c])
            ax.imshow(np.where(valid, err, np.nan), cmap=cm_e, vmin=0, vmax=emax)
            ax.set_axis_off()
            self.axes[ax] = ("err", m)
            ax = fig.add_subplot(gs[2, c])
            fail = np.zeros(valid.shape + (3,), np.float32)
            base = a["left"].astype(np.float32) / 255 * 0.6
            fail[...] = base[..., None]
            fail[valid & (err > 3)] = (0.95, 0.15, 0.15)
            fail[valid & ~np.isfinite(d)] = (0.25, 0.5, 0.95)
            ax.imshow(fail)
            ax.set_axis_off()
            self.axes[ax] = ("fail", m)
            ax = fig.add_subplot(gs[3, c])
            e = err[est]
            ax.hist(np.clip(e, 0, 10), bins=60, color=METHODS[m].color if m in METHODS else "grey", log=True)
            ax.axvline(3, color="#c62828", lw=0.8)
            ax.set_xlim(0, 10)
            ax.set_yticks([])
            ax.tick_params(labelsize=6)
        self.canvas.draw()
        p = self.pairs[self.pid()]
        srcs = {m: p["predictions"].get(m, "live") for m in ms}
        self.src.set_cached(f"pair {self.pid()} from data/neural_stereo/stereo_v1; maps: "
                            + "; ".join(f"{method_label(m)}: {s}" for m, s in srcs.items())
                            + ". Rows per method: disparity · |error| (0 to scale) · failures (red > 3 px, blue "
                              "missing) · log histogram of |error| (red line 3 px). Image-level numbers above are recomputed from the displayed maps (float16 storage); "
                              "table values are the saved per-pair rows.")

    def on_click(self, ev):
        if ev.inaxes is None or ev.xdata is None:
            return
        u, v = int(round(ev.xdata)), int(round(ev.ydata))
        a = self.arr
        h, w = a["left"].shape
        if not (0 <= u < w and 0 <= v < h):
            return
        g = float(a["disparity"][v, u])
        lines = [f"<b>pixel (u={u}, v={v})</b>; grey L {a['left'][v, u]}, R {a['right'][v, u]}",
                 f"valid {bool(a['valid'][v, u])}, occluded {bool(a['occluded'][v, u])}",
                 f"ground truth: d = {g:.3f} px, Z = {self.fB / g:.4f} m" if math.isfinite(g) and g > 0
                 else "ground truth: none (background / invalid)"]
        for m in self.selected():
            d, src = self.prediction(m)
            dv = float(d[v, u])
            if math.isfinite(dv) and dv > 0:
                z = self.fB / dv
                s = f"{method_label(m)} [{src}]: d = {dv:.3f} px, Z = {z:.4f} m"
                if math.isfinite(g) and g > 0:
                    s += f", |Δd| = {abs(dv - g):.3f} px, |ΔZ| = {abs(z - self.fB / g) * 1000:.1f} mm"
            else:
                s = f"{method_label(m)} [{src}]: no estimate"
            lines.append(s)
        self.inspect.setText("<br>".join(lines))

    # ------------------------------------------------------------------ tables
    def fill_pair_table(self):
        p = self.pairs[self.pid()]
        reg = self.region.currentText()
        rows = []
        for m, regs in p["metrics"].items():
            r = regs.get(reg)
            if not r:
                continue
            info = METHODS.get(m)
            rows.append({"method": method_label(m), "family": info.family if info else "", "views": info.views if info else "",
                         **{k: r.get(k, math.nan) for k in PAIR_COLS[3:]},
                         "source": f"outputs/experiments/phase6/stereo/rows/accuracy__{m}.csv "
                                   f"(group {p['split']}|{reg}, trial {p['index']}, seed {p['scene_seed']})"})
        self.t_pair.set_rows(rows, PAIR_COLS,
                             note=f"Saved per-pair rows for {self.pid()}, region '{reg}'. time_s = time of the "
                                  "saved run on the benchmark machine (see Models tab for hardware).")

    def fill_bench(self):
        s = self.ctx.summary("phase6_stereo")
        if not s:
            return
        rows = T.stereo_accuracy(s, self.split_cb.currentText(), self.region_b.currentText())
        for r in rows:
            r["method"] = method_label(r["method"])
        cols = ["method", "pairs", "coverage", "epe", "epe_median_pair", "bad1", "bad2", "bad3",
                "bad3_incl_missing", "depth_absrel", "depth_mae_m", "time_s"]
        self.t_bench.set_rows(rows, cols, note="Mean over pairs (as in the Phase 6 report); epe_median_pair = median "
                                               "over pairs. PatchMatch: first 24 test pairs only. Source: "
                                               "outputs/experiments/phase6/stereo/summary.json")

    def fill_models(self):
        s = self.ctx.summary("phase6_stereo")
        hw = self.ctx.bundle.hardware
        tim = {(r["method"], r["device"]): r for r in T.timing(s)} if s else {}
        rows = []
        for m in ("bm_zncc", "sgm_zncc", "sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow", "raft_middlebury",
                  "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch"):
            info = METHODS[m]
            for dev in ("cpu", "cuda"):
                t = tim.get((m, dev))
                if t is None:
                    continue
                rows.append({"method": info.label, "family": info.family, "views": info.views,
                             "trained here": info.training, "device": "GPU" if dev == "cuda" else "CPU",
                             "hardware": hw.get("gpu") if dev == "cuda" else hw.get("cpu"),
                             "latency_median_s": t["latency_median_s"], "latency_p95_s": t["latency_p95_s"],
                             "gpu_peak_mb": t["gpu_peak_mb"], "parameters": PARAMETERS.get(m, math.nan),
                             "checkpoint_mb": t["checkpoint_mb"], "source": t["source"]})
            if not any((m, d) in tim for d in ("cpu", "cuda")):
                rows.append({"method": info.label, "family": info.family, "views": info.views,
                             "trained here": info.training, "device": "—", "hardware": "not timed",
                             "parameters": PARAMETERS.get(m, math.nan), "source": "not in the timing study"})
        self.t_models.set_rows(rows, note="Timing study on one 640×480 pair (test/s800000_r0), median of repeats; "
                                          "GPU and CPU latencies are different hardware and not equivalent. "
                                          "PatchMatch timing: Phase 6 report (single run).")

    # ------------------------------------------------------------------ live
    def run_live(self):
        ms = [m for m, c in self.checks.items() if c.isChecked()]
        blocked = {}
        for m in ms:
            ok, why = checkpoint_status(m)
            if not ok:
                blocked[m] = why
        run = [m for m in ms if m not in blocked]
        self.live_note.setText("; ".join(f"{method_label(m)} skipped: {w}" for m, w in blocked.items()))
        if not run:
            return
        self.job.started()
        self.runner.start("mv3d.app.live.stereo:stereo_job", {"file": self.pid(), "methods": run})

    def on_live(self, res, wall):
        pid = res["file"]
        self.live_results.setdefault(pid, {}).update(res["results"])
        if res["errors"]:
            self.live_note.setText("; ".join(f"{method_label(m)}: {e}" for m, e in res["errors"].items()))
        p = self.pairs[pid]
        rows = []
        for m, r in res["results"].items():
            live = r["metrics"]["all"]
            cached = p["metrics"].get(m, {}).get("all", {})
            for k in ("coverage", "epe", "bad1", "bad3", "bad3_incl_missing"):
                rows.append({"method": method_label(m), "metric": k, "live": live.get(k, math.nan),
                             "cached": cached.get(k, math.nan),
                             "abs_diff": abs(live.get(k, math.nan) - cached.get(k, math.nan)),
                             "live hardware": r["hardware"], "live time_s": r["time_s"],
                             "source": "live run vs outputs/experiments/phase6/stereo/rows"})
        self.t_live.set_rows(rows, note=f"LIVE measurements on {pid} (wall {wall:.1f} s including worker start-up), "
                                        "compared with the saved rows of the same pair.")
        self.redraw()

    def prepare_screenshot(self):
        self.pair.setCurrentIndex(0)
