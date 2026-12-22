"""Tab 4 - sparse 3D reconstruction (Phases 2-3): cameras, points, bundle adjustment, errors, registration."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QLabel, QPushButton, QSlider, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from mv3d.app.results import tables as T

from ..base import LabTab
from ..runner import JobRunner
from ..widgets import JobPanel, MetricTable, PlotCanvas, SourceLabel, Viewer3D, heading


class SparseTab(LabTab):
    title = "4  Sparse SfM"

    def build(self):
        b = self.ctx.bundle
        self.outer.addWidget(heading(
            "Sparse reconstruction: incremental SfM and bundle adjustment",
            "Our Phase 3 pipeline (SIFT, ratio test, essential-matrix RANSAC, union-find tracks) feeding our Phase 2 "
            "incremental SfM (P3P registration, robust triangulation, Schur-complement LM bundle adjustment). The "
            "estimate is aligned to the truth with a Sim(3) fitted on camera centres before errors are computed."))
        if b is None or not b.scene_seeds():
            self.missing("The demo bundle has no SfM scenes.")
            return
        self.live: dict[tuple, dict] = {}
        split = QSplitter(Qt.Horizontal)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Reconstruction")
        gl = QVBoxLayout(g)
        self.scene = QComboBox()
        for s in b.scene_seeds():
            self.scene.addItem(f"scene {s} (32 views)", s)
        self.variant = QComboBox()
        self.variant.addItem("with bundle adjustment (geometric schedule, as Phases 3-6)", "")
        self.variant.addItem("without bundle adjustment (BA mode 'none', Phase 6.5 run)", "noba_")
        self.colour = QComboBox()
        for k, v in (("grey", "point grey value"), ("dist", "distance to true surface"), ("track", "track length")):
            self.colour.addItem(v, k)
        self.colour.setCurrentIndex(1)
        self.gt = QCheckBox("true cameras (green)")
        self.gt.setChecked(True)
        self.est = QCheckBox("estimated cameras (orange)")
        self.est.setChecked(True)
        self.surface = QCheckBox("true surfaces")
        for w in (QLabel("Scene"), self.scene, QLabel("Variant"), self.variant, QLabel("Colour"), self.colour,
                  self.gt, self.est, self.surface):
            gl.addWidget(w)
        sl.addWidget(g)
        g = QGroupBox("Incremental registration (replay)")
        gl = QVBoxLayout(g)
        self.step = QSlider(Qt.Horizontal)
        self.step_label = QLabel()
        self.step_label.setObjectName("source")
        self.step_label.setWordWrap(True)
        self.play = QPushButton("Play")
        gl.addWidget(self.step)
        gl.addWidget(self.step_label)
        gl.addWidget(self.play)
        note = QLabel("Replays the recorded registration order with the <i>final</i> poses; points appear once two "
                      "registered cameras see them. Intermediate (pre-BA) poses were not recorded.")
        note.setObjectName("source")
        note.setWordWrap(True)
        gl.addWidget(note)
        sl.addWidget(g)
        g = QGroupBox("Live SfM")
        gl = QVBoxLayout(g)
        self.live_ba = QComboBox()
        for m in ("geometric", "every", "final", "none"):
            self.live_ba.addItem(f"BA mode: {m}", m)
        gl.addWidget(self.live_ba)
        self.runner = JobRunner(self)
        self.job = JobPanel(self.runner, "Run SfM (~1 min)")
        gl.addWidget(self.job)
        self.job.setEnabled(self.ctx.live)
        sl.addWidget(g)
        sl.addStretch(1)
        side.setMaximumWidth(310)
        split.addWidget(side)
        right = QSplitter(Qt.Vertical)
        self.viewer = Viewer3D()
        right.addWidget(self.viewer)
        tabs = QTabWidget()
        self.t = MetricTable(export_name="sfm_metrics.csv", digits=4)
        tabs.addTab(self.t, "Metrics")
        self.plots = PlotCanvas(figsize=(10, 2.8))
        tabs.addTab(self.plots, "Errors and distributions")
        self.ba_plot = PlotCanvas(figsize=(10, 2.8))
        tabs.addTab(self.ba_plot, "Bundle-adjustment log")
        self.t_agg = MetricTable(export_name="phase6_sfm.csv", digits=4)
        tabs.addTab(self.t_agg, "Saved SfM study (Phase 6, scenes 3000-3002)")
        right.addWidget(tabs)
        right.setSizes([560, 320])
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        self.timer = QTimer(self)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.tick)
        self.play.clicked.connect(self.toggle_play)
        self.scene.currentIndexChanged.connect(self.load)
        self.variant.currentIndexChanged.connect(self.load)
        for w in (self.colour,):
            w.currentIndexChanged.connect(self.draw3d)
        for w in (self.gt, self.est, self.surface):
            w.toggled.connect(self.draw3d)
        self.step.valueChanged.connect(self.draw3d)
        self.job.run_btn.clicked.connect(self.run_live)
        self.runner.finished.connect(self.on_live)
        s = self.ctx.summary("phase6_sfm")
        if s:
            rows = T.sfm_table(s)
            self.t_agg.set_rows(rows, note="Saved Phase 6 SfM study with four matchers on the Phase 3 scenes "
                                           "(median over 3 scenes): different scenes from the ones shown above.")
        self.load()

    def data(self) -> tuple[dict, dict, str]:
        seed, pre = self.scene.currentData(), self.variant.currentData()
        meta, a = self.ctx.bundle.scene(seed)
        if (seed, "live") in self.live:
            return self.live[(seed, "live")]["meta"], self.live[(seed, "live")]["arr"], ""
        return meta, a, pre

    def load(self):
        meta, a, pre = self.data()
        order = (meta["sfm"] if not pre else meta["sfm_noba"])["registration_order"]
        self.order = order
        self.step.blockSignals(True)
        self.step.setRange(2, len(order))
        self.step.setValue(len(order))
        self.step.blockSignals(False)
        self.fill()
        self.draw3d()

    def draw3d(self):
        meta, a, pre = self.data()
        v = self.viewer
        k = self.step.value()
        reg_now = np.zeros(len(a["R_gt"]), bool)
        reg_now[self.order[:k]] = True
        P = a[pre + "points"]
        first = a[pre + "point_first_step"]
        sel = first < k
        self.step_label.setText(f"step {k}/{len(self.order)}: {int(reg_now.sum())} cameras, {int(sel.sum()):,} of "
                                f"{len(P):,} points (initial pair {meta['sfm'].get('init_pair')})")
        if not v.ok:
            return
        v.clear()
        mode = self.colour.currentData()
        if mode == "dist":
            v.points("pts", P[sel], scalars=np.minimum(1000 * np.abs(a[pre + "point_dist"][sel]), 10), cmap="magma_r",
                     clim=(0, 10), size=3, scalar_title="dist to surface [mm]")
        elif mode == "track":
            v.points("pts", P[sel], scalars=a[pre + "track_length"][sel], cmap="viridis", size=3,
                     scalar_title="track length")
        else:
            v.points("pts", P[sel], color="#eceff1", size=3)
        K = a["K"]
        if self.gt.isChecked():
            v.frustums("gt", [K] * len(a["R_gt"]), a["R_gt"], a["t_gt"], color="#66bb6a", scale=0.3)
        if self.est.isChecked():
            v.frustums("est", [K] * len(a["R_gt"]), a[pre + "R_sfm"], a[pre + "t_sfm"], color="#ffa726", scale=0.3,
                       mask=reg_now & a[pre + "registered"])
        if self.surface.isChecked():
            v.quads("surface", a["mesh"], opacity=0.2)
        v.text(f"scene {meta['seed']} · {'LIVE' if (meta['seed'], 'live') in self.live else 'CACHED (recomputed)'} · "
               f"{'with BA' if not pre else 'no BA'}")
        C = np.einsum("vji,vj->vi", a["R_gt"], -a["t_gt"])  # true camera centres frame the view
        v.view("iso", around=C)

    def fill(self):
        seed = self.scene.currentData()
        meta, a = self.ctx.bundle.scene(seed)
        rows = []
        for tag, key, lab in (("", "sfm", "with BA"), ("noba_", "sfm_noba", "no BA")):
            m = meta[key]["metrics"]
            rows.append({"variant": lab, **m, "source": f"scenes/scene_{seed}.json › {key} (recomputed, seed {seed})"})
        if (seed, "live") in self.live:
            rows.append({"variant": "LIVE: " + self.live[(seed, "live")]["meta"]["sfm"]["ba_mode"],
                         **self.live[(seed, "live")]["meta"]["sfm"]["metrics"], "source": "live run"})
        self.t.set_rows(rows, note="Errors after Sim(3) alignment on camera centres. reproj_rms_px over all "
                                   "observations kept by the reconstruction.")
        fig = self.plots.clear()
        axs = fig.subplots(1, 4)
        for pre, lab, col in (("", "with BA", "#00897b"), ("noba_", "no BA", "#e53935")):
            e = a[pre + "obs_reproj_err"]
            axs[0].hist(np.clip(e, 0, 3), bins=60, histtype="step", color=col, label=lab, density=True)
            axs[1].bar(np.arange(len(a["R_gt"])) + (0.2 if pre else -0.2), a[pre + "rot_err_deg"], width=0.4, color=col,
                       label=lab)
            axs[2].bar(np.arange(len(a["R_gt"])) + (0.2 if pre else -0.2), 1000 * a[pre + "center_err_m"], width=0.4,
                       color=col, label=lab)
        tl = a["track_length"]
        axs[3].hist(tl, bins=np.arange(1.5, tl.max() + 1.5), color="#5e35b1")
        axs[0].set_title("reprojection error [px] (clipped 3)")
        axs[1].set_title("rotation error per camera [deg]")
        axs[2].set_title("centre error per camera [mm]")
        axs[3].set_title("track length (with BA)")
        axs[0].legend()
        for ax in axs[1:3]:
            ax.set_xlabel("camera")
        self.plots.draw()
        fig = self.ba_plot.clear()
        ax = fig.subplots()
        log = meta["sfm"]["ba_log"]
        if log:
            x = np.arange(len(log))
            ax.plot(x, [e["rms_before_px"] for e in log], "o-", label="RMS before BA", color="#e53935")
            ax.plot(x, [e["rms_after_px"] for e in log], "o-", label="RMS after BA", color="#00897b")
            ax2 = ax.twinx()
            ax2.bar(x, [e["cameras"] for e in log], alpha=0.15, color="#455a64")
            ax2.set_ylabel("cameras in BA")
            ax2.grid(False)
            ax.set_xlabel("BA call")
            ax.set_ylabel("reprojection RMS [px]")
            ax.set_title(f"{len(log)} bundle adjustments during incremental SfM (tags: "
                         f"{', '.join(sorted({e['tag'] for e in log}))})")
            ax.legend(loc="upper right")
        self.ba_plot.draw()
        self.src.set_cached(f"scene {seed}: {meta['provenance']}. Check vs saved Phase 6 setup: registered "
                            f"{meta['check'].get('registered_recomputed')} (saved {meta['check'].get('registered_saved')}).")

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("Play")
        else:
            if self.step.value() >= self.step.maximum():
                self.step.setValue(2)
            self.timer.start()
            self.play.setText("Pause")

    def tick(self):
        if self.step.value() >= self.step.maximum():
            self.toggle_play()
            return
        self.step.setValue(self.step.value() + 1)

    def run_live(self):
        self.job.started()
        self.runner.start("mv3d.app.live.sfm:sfm_job", {"seed": self.scene.currentData(),
                                                        "ba_mode": self.live_ba.currentData()})

    def on_live(self, res, wall):
        self.live[(res["meta"]["seed"], "live")] = res
        self.variant.setCurrentIndex(0)
        self.load()
        self.src.set_live(f"SfM run now on this machine in {wall:.0f} s (BA mode {res['meta']['sfm']['ba_mode']}).")

    def shutdown(self):
        if hasattr(self, "viewer"):
            self.viewer.close()
