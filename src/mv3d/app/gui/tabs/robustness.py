"""Tab 8 - robustness laboratory: saved degradation studies, failure regions, and live degraded runs."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QSpinBox, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from mv3d.app.live.common import checkpoint_status
from mv3d.app.results import tables as T
from mv3d.app.results.catalog import method_color, method_label

from .. import style
from ..base import LabTab
from ..runner import JobRunner
from ..widgets import JobPanel, MetricTable, PlotCanvas, SourceLabel, heading

KINDS = {"noise": "sensor noise sigma [DN]", "motion_blur": "horizontal motion blur [px]",
         "defocus": "defocus radius [px]", "exposure": "right-image gain", "jpeg": "JPEG quality",
         "vertical_shift": "vertical misalignment [px] (rectification error)",
         "yaw_error": "right-camera yaw error [deg] (calibration error)", "baseline": "baseline [m] (re-rendered)"}
ROB_METHODS = ("sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full", "tiny_scratch")
NOT_EVALUATED = [
    "Real-image degradations (all degradations were applied to synthetic pairs; Middlebury was evaluated clean only).",
    "Robustness of the fused 3D reconstruction to image degradations (only two-view disparity was degraded).",
    "Non-Lambertian surfaces, specularities, transparency, illumination changes other than a global gain.",
    "Rolling shutter, lens distortion left uncorrected in stereo pairs, dynamic scenes.",
    "Repeated textures, textureless regions and occlusions were *not* varied as controlled levels: they are measured "
    "as pixel regions of the benchmark pairs (table 'Difficult regions').",
    "Geometric outliers were studied for the geometric solvers (Phase 1/2), not for the networks.",
]


class RobustnessTab(LabTab):
    title = "8  Robustness lab"

    def build(self):
        self.outer.addWidget(heading(
            "Robustness laboratory",
            "Saved Phase 6 degradation study: 12 synthetic test pairs per level (baseline: 4 re-rendered pairs). "
            "Verdicts compare the fully fine-tuned and the pretrained RAFT-Stereo, and the best classical with the "
            "best learned method, at each level. Conditions that were never evaluated are listed, not claimed."))
        self.st = self.ctx.summary("phase6_stereo")
        if not self.st:
            self.missing("No Phase 6 stereo summary in the bundle.")
            return
        self.rows = T.robustness(self.st)
        tabs = QTabWidget()
        # --- saved study
        w = QWidget()
        wl = QVBoxLayout(w)
        row = QHBoxLayout()
        self.kind = QComboBox()
        for k, v in KINDS.items():
            self.kind.addItem(v, k)
        self.metric_cb = QComboBox()
        self.metric_cb.addItem("EPE [px]", "epe")
        self.metric_cb.addItem("bad-3 incl. missing", "bad3_incl_missing")
        row.addWidget(QLabel("Degradation:"))
        row.addWidget(self.kind, 1)
        row.addWidget(QLabel("Metric:"))
        row.addWidget(self.metric_cb)
        wl.addLayout(row)
        sp = QSplitter(Qt.Vertical)
        self.plot = PlotCanvas(figsize=(9, 3.6))
        sp.addWidget(self.plot)
        self.table = MetricTable(export_name="robustness.csv", digits=4)
        sp.addWidget(self.table)
        wl.addWidget(sp, 1)
        tabs.addTab(w, "Degradation study (saved)")
        # --- regions
        w = QWidget()
        wl = QVBoxLayout(w)
        row = QHBoxLayout()
        self.r_split = QComboBox()
        for s in T.STEREO_SPLITS:
            self.r_split.addItem(s)
        self.r_split.setCurrentText("test")
        self.r_metric = QComboBox()
        for k in ("epe", "bad3_incl_missing", "coverage"):
            self.r_metric.addItem(k)
        row.addWidget(QLabel("Split:"))
        row.addWidget(self.r_split)
        row.addWidget(QLabel("Metric:"))
        row.addWidget(self.r_metric)
        row.addStretch(1)
        wl.addLayout(row)
        sp = QSplitter(Qt.Vertical)
        self.r_plot = PlotCanvas(figsize=(9, 3.4))
        sp.addWidget(self.r_plot)
        self.r_table = MetricTable(export_name="regions.csv", digits=4)
        sp.addWidget(self.r_table)
        wl.addWidget(sp, 1)
        tabs.addTab(w, "Difficult regions (textureless, repeated, occluded)")
        # --- live
        w = QWidget()
        wl = QHBoxLayout(w)
        g = QGroupBox("Live degraded run")
        form = QFormLayout(g)
        self.l_pair = QSpinBox()
        self.l_pair.setRange(0, 11)
        form.addRow("test pair index (0-11)", self.l_pair)
        self.l_kind = QComboBox()
        for k, v in KINDS.items():
            self.l_kind.addItem(v, k)
        form.addRow("degradation", self.l_kind)
        self.l_level = QDoubleSpinBox()
        self.l_level.setRange(0, 100)
        self.l_level.setDecimals(2)
        self.l_level.setValue(10)
        form.addRow("level", self.l_level)
        self.l_checks = {}
        for m in ROB_METHODS:
            c = QCheckBox(method_label(m))
            c.setChecked(m in ("opencv_sgbm", "raft_sceneflow", "raft_ft_full"))
            self.l_checks[m] = c
            form.addRow(c)
        self.runner = JobRunner(self)
        self.job = JobPanel(self.runner, "Run")
        form.addRow(self.job)
        self.job.setEnabled(self.ctx.live)
        self.l_note = QLabel("" if self.ctx.live else "Demo mode: start with --mode live.")
        self.l_note.setWordWrap(True)
        self.l_note.setObjectName("source")
        form.addRow(self.l_note)
        g.setMaximumWidth(330)
        wl.addWidget(g)
        sp = QSplitter(Qt.Vertical)
        self.l_plot = PlotCanvas(figsize=(9, 4))
        sp.addWidget(self.l_plot)
        self.l_table = MetricTable(export_name="robustness_live.csv", digits=4)
        sp.addWidget(self.l_table)
        wl.addWidget(sp, 1)
        tabs.addTab(w, "Live degradation")
        nb = QTextBrowser()
        nb.setHtml("<h3>Not evaluated in this project</h3><ul>" + "".join(f"<li>{x}</li>" for x in NOT_EVALUATED)
                   + "</ul><p>Geometric outliers and camera-baseline variation <i>were</i> evaluated: see tab 2 "
                     "(Phase 1 outlier sweeps) and the 'baseline' degradation here.</p>")
        tabs.addTab(nb, "Not evaluated")
        self.outer.addWidget(tabs, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        for w in (self.kind, self.metric_cb):
            w.currentIndexChanged.connect(self.draw_study)
        for w in (self.r_split, self.r_metric):
            w.currentIndexChanged.connect(self.draw_regions)
        self.l_kind.currentIndexChanged.connect(self.default_level)
        self.job.run_btn.clicked.connect(self.run_live)
        self.runner.finished.connect(self.on_live)
        self.draw_study()
        self.draw_regions()

    def draw_study(self):
        kind, met = self.kind.currentData(), self.metric_cb.currentData()
        rows = [r for r in self.rows if r["degradation"] == kind]
        fig = self.plot.clear()
        ax = fig.subplots()
        by = {}
        for m in ROB_METHODS:
            rr = sorted((r for r in rows if r["method"] == m), key=lambda r: r["level"])
            if rr:
                by[m] = {r["level"]: r for r in rr}
                ax.plot([r["level"] for r in rr], [r[met] for r in rr], "o-", color=method_color(m), label=method_label(m))
        ax.set_xlabel(KINDS[kind])
        ax.set_ylabel(self.metric_cb.currentText())
        ax.set_yscale("log")
        ax.set_title(f"Saved robustness study: {KINDS[kind]}")
        ax.legend(fontsize=7)
        self.plot.draw()
        out = []
        levels = sorted({r["level"] for r in rows})
        for lv in levels:
            g = {m: by[m][lv][met] for m in by if lv in by[m]}
            pre, ft = g.get("raft_sceneflow", math.nan), g.get("raft_ft_full", math.nan)
            ratio = ft / pre if pre and math.isfinite(pre) and pre > 0 else math.nan
            verdict = ("fine-tuning helps" if ratio < 0.8 else "fine-tuning hurts" if ratio > 1.25 else "about equal") \
                if math.isfinite(ratio) else "—"
            cl = min((g[m] for m in ("sgm_census", "opencv_sgbm") if m in g), default=math.nan)
            le = min((g[m] for m in ("raft_sceneflow", "raft_ft_full", "tiny_scratch") if m in g), default=math.nan)
            out.append({"level": lv, **{method_label(m): v for m, v in g.items()}, "FT / pretrained": ratio,
                        "fine-tuning": verdict, "classical beats learned": bool(cl < le) if math.isfinite(cl) else "—",
                        "pairs": next(iter(by.values()))[lv]["pairs"] if by else 0,
                        "source": f"phase6_stereo › robustness › <method> › {kind}=<level>|all (mean over pairs)"})
        self.table.set_rows(out, note="Verdict thresholds (display only): FT/pretrained < 0.8 helps, > 1.25 hurts. "
                                      "'classical beats learned': best of SGM census / SGBM lower than best learned.")
        self.src.set_cached("outputs/experiments/phase6/stereo/summary.json › robustness; degradations from "
                            "mv3d.datasets.degradations (applied to the 12 first test pairs, seed [pair, 7]).")

    def draw_regions(self):
        split, met = self.r_split.currentText(), self.r_metric.currentText()
        rows = T.stereo_regions(self.st, split, met)
        fig = self.r_plot.clear()
        ax = fig.subplots()
        regs = list(T.REGIONS)
        x = np.arange(len(regs))
        ms = [r for r in rows if r["method"] in ("sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow",
                                                  "raft_ft_full", "tiny_scratch")]
        w = 0.8 / max(len(ms), 1)
        for k, r in enumerate(ms):
            ax.bar(x + (k - len(ms) / 2 + 0.5) * w, [r[g] for g in regs], w, color=method_color(r["method"]),
                   label=method_label(r["method"]))
        ax.set_xticks(x, regs)
        ax.set_ylabel(met)
        if met != "coverage":
            ax.set_yscale("log")
        ax.set_title(f"Per-region accuracy on the {split} split (mean over pairs)")
        ax.legend(fontsize=7, ncol=3)
        self.r_plot.draw()
        for r in rows:
            r["method"] = method_label(r["method"])
        self.r_table.set_rows(rows, note="Regions: texture classes of the generator (textured, weak, uniform = "
                                         "textureless, repeated), depth discontinuities (3 px band), slanted (> 60°), "
                                         "occluded (visible in the left view only).")

    def default_level(self):
        defaults = {"noise": 10, "motion_blur": 7, "defocus": 2, "exposure": 0.6, "jpeg": 30, "vertical_shift": 1,
                    "yaw_error": 0.2, "baseline": 0.2}
        self.l_level.setValue(defaults[self.l_kind.currentData()])

    def run_live(self):
        ms = [m for m, c in self.l_checks.items() if c.isChecked() and checkpoint_status(m)[0]]
        if not ms:
            self.l_note.setText("No runnable method selected (missing checkpoints or PyTorch).")
            return
        k = self.l_pair.value()
        file = f"test/s{800000 + k // 3}_r{k % 3}.npz"
        self.job.started()
        self.runner.start("mv3d.app.live.stereo:stereo_job",
                          {"file": file, "methods": ms, "pair_index": k,
                           "degradation": (self.l_kind.currentData(), self.l_level.value())})

    def on_live(self, res, wall):
        fig = self.l_plot.clear()
        ms = list(res["results"])
        axs = fig.subplots(1, 2 + len(ms))
        axs[0].imshow(res["left"], cmap="gray")
        axs[0].set_title("degraded left", fontsize=8)
        axs[1].imshow(res["right"], cmap="gray")
        axs[1].set_title("degraded right", fontsize=8)
        gt = res["disparity"]
        lo, hi = np.nanpercentile(gt, [1, 99])
        rows = []
        for ax, m in zip(axs[2:], ms):
            r = res["results"][m]
            ax.imshow(r["disparity"], cmap=style.DISP_CMAP, vmin=lo, vmax=hi)
            a = r["metrics"]["all"]
            ax.set_title(f"{method_label(m)}\nEPE {a.get('epe', math.nan):.2f}, bad-3m {a.get('bad3_incl_missing', math.nan):.3f}",
                         fontsize=8)
            rows.append({"method": method_label(m), **{k: a.get(k, math.nan) for k in ("coverage", "epe", "bad1", "bad3",
                                                                                         "bad3_incl_missing")},
                         "time_s": r["time_s"], "hardware": r["hardware"], "source": "live run"})
        for ax in axs:
            ax.set_axis_off()
        self.l_plot.draw()
        kind, lv = res["degradation"]
        self.l_table.set_rows(rows, note=f"LIVE: {res['file']}, {KINDS[kind]} = {lv:g} (wall {wall:.1f} s). "
                                         + "; ".join(f"{k}: {v}" for k, v in res["errors"].items()))
