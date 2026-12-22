"""Tab 3 - feature detection and matching: identical image pair for every method, keypoints, putative and
verified matches, ground-truth correctness, epipolar lines, and why more matches need not mean better poses."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from mv3d.app.live.matching import MATCHERS
from mv3d.app.results import tables as T
from mv3d.app.results.catalog import METHODS, method_color, method_label

from ..base import LabTab
from ..runner import JobRunner
from ..widgets import JobPanel, MetricTable, PlotCanvas, SourceLabel, heading

GROUPS = ("same_ring_22.5deg", "same_ring_45deg", "same_ring_67.5deg", "same_ring_90deg", "cross_ring")


class MatchingTab(LabTab):
    title = "3  Features & matching"

    def build(self):
        b = self.ctx.bundle
        self.outer.addWidget(heading(
            "Feature detection and matching",
            "The same two rendered views for every method (scene 3000, views 0 and 2, 45° apart). A match is "
            "<i>correct</i> if it lies within 2 px of the exact transfer through the true surfaces; <i>verified</i> "
            "= inlier of the Phase 3 essential-matrix RANSAC. SuperPoint and LightGlue are pretrained only "
            "(not trained in this project)."))
        if b is None or not b.has("matching/pair.npz"):
            self.missing("The demo bundle has no matching example.")
            return
        self.data = {"source": "CACHED", "npz": b.npz("matching/pair.npz"), "meta": b.json("matching/pair.json")}
        split = QSplitter(Qt.Horizontal)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Display")
        gl = QVBoxLayout(g)
        self.method = QComboBox()
        gl.addWidget(QLabel("Method"))
        gl.addWidget(self.method)
        self.show_cb = QComboBox()
        for k, v in (("verified", "verified inliers / rejected outliers"), ("correct", "correct / wrong (ground truth)"),
                     ("putative", "all putative matches"), ("keypoints", "detected keypoints")):
            self.show_cb.addItem(v, k)
        gl.addWidget(QLabel("Show"))
        gl.addWidget(self.show_cb)
        self.epi = QCheckBox("true epipolar lines (12 matches)")
        gl.addWidget(self.epi)
        self.compare = QCheckBox("compare all methods (grid)")
        self.compare.setChecked(True)
        gl.addWidget(self.compare)
        sl.addWidget(g)
        g = QGroupBox("Live matching")
        form = QFormLayout(g)
        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(0.5, 0.99)
        self.ratio.setSingleStep(0.05)
        self.ratio.setValue(0.8)
        form.addRow("Lowe ratio (SIFT/ORB)", self.ratio)
        self.ransac = QDoubleSpinBox()
        self.ransac.setRange(0.25, 10)
        self.ransac.setSingleStep(0.25)
        self.ransac.setValue(2.0)
        form.addRow("RANSAC threshold [px]", self.ransac)
        self.sep = QComboBox()
        for j, deg in ((1, 22.5), (2, 45.0), (3, 67.5), (4, 90.0)):
            self.sep.addItem(f"{deg:g}° (views 0 and {j})", j)
        self.sep.setCurrentIndex(1)
        form.addRow("camera separation", self.sep)
        self.runner = JobRunner(self)
        self.job = JobPanel(self.runner, "Run matchers")
        form.addRow(self.job)
        self.job.setEnabled(self.ctx.live)
        sl.addWidget(g)
        sl.addStretch(1)
        side.setMaximumWidth(320)
        split.addWidget(side)
        right = QSplitter(Qt.Vertical)
        self.canvas = PlotCanvas(figsize=(10, 6))
        right.addWidget(self.canvas)
        tabs = QTabWidget()
        self.t_pair = MetricTable(export_name="matching_pair.csv")
        tabs.addTab(self.t_pair, "This pair")
        w = QWidget()
        wl = QVBoxLayout(w)
        self.group = QComboBox()
        for gname in GROUPS:
            self.group.addItem(gname)
        self.group.setCurrentIndex(1)
        self.group.currentIndexChanged.connect(self.fill_agg)
        wl.addWidget(self.group)
        self.t_agg = MetricTable(export_name="matching_phase6.csv")
        wl.addWidget(self.t_agg)
        tabs.addTab(w, "Phase 6 benchmark (3 scenes)")
        w = QWidget()
        wl = QVBoxLayout(w)
        self.more_plot = PlotCanvas(figsize=(8, 2.6), toolbar=False)
        wl.addWidget(self.more_plot, 1)
        self.t_sfm = MetricTable(export_name="sfm_by_matcher.csv")
        wl.addWidget(self.t_sfm, 1)
        tabs.addTab(w, "More matches ≠ better poses")
        right.addWidget(tabs)
        right.setSizes([520, 330])
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        for w in (self.method, self.show_cb):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.epi, self.compare):
            w.toggled.connect(self.redraw)
        self.job.run_btn.clicked.connect(self.run_live)
        self.runner.finished.connect(self.on_live)
        self.load_methods()
        self.fill_agg()
        self.fill_sfm()

    # ------------------------------------------------------------------ data
    def methods(self) -> list[str]:
        if self.data["source"] == "CACHED":
            return [m for m in MATCHERS if f"{m}::matches" in self.data["npz"].files]
        return list(self.data["results"])

    def get(self, m: str) -> dict:
        if self.data["source"] == "CACHED":
            z = self.data["npz"]
            return {k: z[f"{m}::{k}"] for k in ("kp_i", "kp_j", "matches", "inliers", "correct")}
        return self.data["results"][m]

    def images(self):
        if self.data["source"] == "CACHED":
            z = self.data["npz"]
            return z["image_i"], z["image_j"]
        return self.data["images"]

    def cams(self):
        if self.data["source"] == "CACHED":
            z = self.data["npz"]
            return [(z["K"], z["R_i"], z["t_i"]), (z["K"], z["R_j"], z["t_j"])]
        return self.data["cams"]

    def load_methods(self):
        self.method.blockSignals(True)
        self.method.clear()
        for m in self.methods():
            self.method.addItem(method_label(m), m)
        self.method.blockSignals(False)
        self.fill_pair()
        self.redraw()

    # ------------------------------------------------------------------ drawing
    def draw_pair(self, ax, m: str, mode: str, epi: bool):
        I, J = self.images()
        w = I.shape[1]
        ax.imshow(np.hstack([I, J]), cmap="gray")
        r = self.get(m)
        mm = r["matches"]
        if mode == "keypoints":
            ax.scatter(*r["kp_i"].T, s=2, c="#ffca28")
            ax.scatter(r["kp_j"][:, 0] + w, r["kp_j"][:, 1], s=2, c="#ffca28")
        else:
            ua, ub = r["kp_i"][mm[:, 0]], r["kp_j"][mm[:, 1]]
            if mode == "verified":
                good = r["inliers"]
            elif mode == "correct":
                good = r["correct"]
            else:
                good = np.ones(len(mm), bool)
            for (x1, y1), (x2, y2), ok in zip(ua, ub, good):
                ax.plot([x1, x2 + w], [y1, y2], lw=0.45, color="#43a047" if ok else "#e53935", alpha=0.9)
        if epi:
            (K, Ri, ti), (_, Rj, tj) = self.cams()
            from mv3d.geometry.epipolar import essential_from_pose, fundamental_from_essential
            from mv3d.geometry.transforms import relative_pose

            R, t = relative_pose(Ri, ti, Rj, tj)
            F = fundamental_from_essential(essential_from_pose(R, t), K, K)
            xs = np.array([0, w - 1])
            for (x1, y1) in r["kp_i"][mm[:12, 0]]:
                l = F @ np.r_[x1, y1, 1.0]
                ax.plot(xs + w, -(l[0] * xs + l[2]) / l[1], color="#29b6f6", lw=0.8)
                ax.plot(x1, y1, "o", ms=3, color="#29b6f6")
        ax.set_xlim(0, 2 * w)
        ax.set_ylim(I.shape[0], 0)
        ax.set_axis_off()
        n_ok = int(r["inliers"].sum()) if mode == "verified" else int(r["correct"].sum())
        ax.set_title(f"{method_label(m)}\n{len(r['kp_i'])}/{len(r['kp_j'])} keypoints · {len(mm)} putative · "
                     f"{int(r['inliers'].sum())} verified · {int(r['correct'].sum())} correct", fontsize=8)
        return n_ok

    def redraw(self):
        fig = self.canvas.clear()
        mode, epi = self.show_cb.currentData(), self.epi.isChecked()
        ms = self.methods() if self.compare.isChecked() else [self.method.currentData()]
        ms = [m for m in ms if m]
        if not ms:
            return
        n = len(ms)
        cols = 2 if n > 1 else 1
        axs = np.atleast_1d(fig.subplots((n + 1) // cols, cols)).ravel()
        for ax, m in zip(axs, ms):
            self.draw_pair(ax, m, mode, epi)
        for ax in axs[len(ms):]:
            ax.set_axis_off()
        self.canvas.draw()
        meta = self.data.get("meta", {})
        if self.data["source"] == "CACHED":
            skipped = "; ".join(f"{method_label(k)}: {v}" for k, v in meta.get("skipped", {}).items())
            self.src.set_cached(f"scene {meta.get('scene_seed')} views {meta.get('views')} recomputed by "
                                f"build_demo_bundle.py with the Phase 3/6 settings (ratio 0.8, MAGSAC 2 px). "
                                + (f"Skipped: {skipped}" if skipped else ""))
        else:
            self.src.set_live(f"scene {self.data['seed']} views {self.data['views']}, ratio {self.ratio.value():g}, "
                              f"RANSAC {self.ransac.value():g} px, device {self.data.get('device')}")

    def fill_pair(self):
        from mv3d.app.live.matching import summarize

        rows = []
        for m in self.methods():
            r = self.get(m)
            if self.data["source"] == "CACHED":
                s = self.data["meta"]["methods"][m]
            else:
                s = summarize(r) | {"device": r["device"]}
            rows.append({"method": method_label(m), "trained here": METHODS[m].training, **{k: s[k] for k in (
                "keypoints_i", "keypoints_j", "putative", "correct", "precision", "verified", "verified_correct",
                "verified_precision", "extract_ms_per_image", "match_ms", "verify_ms")}, "device": s.get("device"),
                         "source": "matching/pair.json" if self.data["source"] == "CACHED" else "live run"})
        self.t_pair.set_rows(rows, note=f"{self.data['source']} · timings on "
                                        f"{'the bundle-build machine' if self.data['source'] == 'CACHED' else 'this machine'}"
                                        "; GPU (LightGlue) and CPU (SIFT/ORB) timings are not equivalent.")

    def fill_agg(self):
        s = self.ctx.summary("phase6_matching")
        if not s:
            return
        rows = T.matching_table(s, self.group.currentText())
        for r in rows:
            r["method"] = method_label(r["method"])
        self.t_agg.set_rows(rows, note="Saved Phase 6 matching study: median over 3 scenes of the per-pair means "
                                       "(outputs/experiments/phase6/matching/summary_matching.json).")

    def fill_sfm(self):
        s, mt = self.ctx.summary("phase6_sfm"), self.ctx.summary("phase6_matching")
        if not s or not mt:
            return
        rows = T.sfm_table(s)
        mr = {r["method"]: r for r in T.matching_table(mt, "same_ring_45deg")}
        fig = self.more_plot.clear()
        a, b2 = fig.subplots(1, 2)
        names, vc, rot, pts = [], [], [], []
        for r in rows:
            m = r["method"]
            names.append(method_label(m).replace(" + ", "\n+ "))
            vc.append(mr.get(m, {}).get("verified_correct_per_pair", math.nan))
            rot.append(r["rotation_err_deg_median"])
            pts.append(r["num_points"])
        cols = [method_color(r["method"]) for r in rows]
        a.bar(names, vc, color=cols)
        a.set_title("correct verified matches per pair (45°)")
        b2.bar(names, rot, color=cols)
        b2.set_title("SfM median rotation error [deg]")
        for ax in (a, b2):
            ax.tick_params(axis="x", labelsize=7)
        self.more_plot.draw()
        for r in rows:
            r["method"] = method_label(r["method"])
        self.t_sfm.set_rows(rows, note="Saved Phase 6 SfM runs (32 views, 3 scenes, median; "
                                       "outputs/experiments/phase6/matching/summary_sfm.json). More correct matches "
                                       "did not reduce the pose error in these runs (Phase 6 report, section 10a).")

    # ------------------------------------------------------------------ live
    def run_live(self):
        self.job.started()
        self.runner.start("mv3d.app.live.matching:matching_job",
                          {"ratio": self.ratio.value(), "ransac_px": self.ransac.value(),
                           "view_j": self.sep.currentData()})

    def on_live(self, res, wall):
        self.data = {"source": "LIVE", **res}
        self.load_methods()
