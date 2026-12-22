"""Tab 6 - dense 3D reconstruction: interactive clouds, surfaces, cameras, metrics at several thresholds."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)

from mv3d.app.results import tables as T
from mv3d.app.results.catalog import method_color, method_label

from ..base import LabTab
from ..runner import JobRunner
from ..widgets import JobPanel, MetricTable, PlotCanvas, SourceLabel, Viewer3D, heading, write_ply

EXTRA_LABELS = {"sparse_sfm": "Sparse SfM points (Phase 3 pipeline)"}
ORDER = ("sparse_sfm", "plane_sweep", "patchmatch", "sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full",
         "tiny_scratch")
SET_NOTE = {"phase4": "Phase 4", "phase5": "Phase 5", "phase6_reconstruction": "Phase 6",
            "phase6_5_reconstruction_tiny": "Phase 6.5 (new run)",
            "phase6_5_reconstruction_scene4001": "Phase 6.5 re-run (display cloud)"}


# Metrics come from the original runs; the Phase 6.5 scene-4001 re-run only supplies display clouds (its
# metrics are a reproducibility check, reported in docs/phase6_5_report.md).
METRIC_SETS = ("phase4", "phase5", "phase6_reconstruction", "phase6_5_reconstruction_tiny")


def label(m: str) -> str:
    return EXTRA_LABELS.get(m, method_label(m))


class DenseTab(LabTab):
    title = "6  Dense 3D"

    def build(self):
        b = self.ctx.bundle
        self.outer.addWidget(heading(
            "Dense 3D reconstruction",
            "Fused point clouds of the Phase 4-6 pipelines on the same rendered scenes. Learned methods here are "
            "<b>two-view</b> depth maps fused over 32 views with the Phase 4 engine; plane sweep and PatchMatch are "
            "<b>multi-view</b> (4 sources per reference view). None is an end-to-end learned MVS network."))
        if b is None or not b.clouds_index:
            self.missing("The demo bundle has no point clouds (python scripts/build_demo_bundle.py).")
            return
        self.index = {c["key"]: c for c in b.clouds_index}
        self.live_clouds: dict[str, dict] = {}
        split = QSplitter(Qt.Horizontal)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Clouds")
        gl = QVBoxLayout(g)
        self.scene = QComboBox()
        for s in sorted({c["scene"] for c in b.clouds_index}):
            self.scene.addItem(f"scene {s}", s)
        self.pose = QComboBox()
        self.pose.addItem("true camera poses", "ground_truth")
        self.pose.addItem("SfM poses (Sim(3)-aligned)", "sfm")
        self.a = QComboBox()
        self.bb = QComboBox()
        self.compare = QCheckBox("side-by-side comparison")
        self.compare.setChecked(True)
        for w, lab in ((self.scene, "Scene"), (self.pose, "Poses"), (self.a, "Left view"), (self.bb, "Right view")):
            gl.addWidget(QLabel(lab))
            gl.addWidget(w)
        gl.addWidget(self.compare)
        sl.addWidget(g)
        g = QGroupBox("Rendering")
        gl = QVBoxLayout(g)
        self.colour = QComboBox()
        for k, v in (("grey", "surface grey value"), ("error", "distance to true surface"),
                     ("height", "height (z)")):
            self.colour.addItem(v, k)
        self.colour.setCurrentIndex(1)
        self.tau = QComboBox()
        for t in T.TAUS_MM:
            self.tau.addItem(f"tau = {t} mm", t)
        self.tau.setCurrentIndex(2)
        self.surface = QCheckBox("ground-truth surface overlay")
        self.cams_gt = QCheckBox("true cameras")
        self.cams_gt.setChecked(True)
        self.cams_sfm = QCheckBox("SfM cameras")
        self.size_cb = QComboBox()
        for s in (1, 2, 3, 4):
            self.size_cb.addItem(f"point size {s}", s)
        self.size_cb.setCurrentIndex(1)
        for w in (self.colour, self.tau, self.size_cb, self.surface, self.cams_gt, self.cams_sfm):
            gl.addWidget(w)
        sl.addWidget(g)
        row = QHBoxLayout()
        self.ply_btn = QPushButton("Export PLY")
        self.ply_btn.clicked.connect(self.export_ply)
        row.addWidget(self.ply_btn)
        self.reset_btn = QPushButton("Reset view")
        row.addWidget(self.reset_btn)
        sl.addLayout(row)
        g = QGroupBox("Live reconstruction")
        gl = QVBoxLayout(g)
        self.live_method = QComboBox()
        for m in ("sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full", "raft_ft_frozen_encoder",
                  "tiny_scratch"):
            self.live_method.addItem(method_label(m), m)
        self.live_views = QComboBox()
        self.live_views.addItem("all 32 views (saved configuration)", None)
        self.live_views.addItem("16 views (every 2nd) — faster, not the saved setting", list(range(0, 32, 2)))
        gl.addWidget(self.live_method)
        gl.addWidget(self.live_views)
        self.runner = JobRunner(self)
        self.job = JobPanel(self.runner, "Reconstruct")
        gl.addWidget(self.job)
        self.job.setEnabled(self.ctx.live)
        if not self.ctx.live:
            gl.addWidget(QLabel("Demo mode: start with --mode live."))
        sl.addWidget(g)
        sl.addStretch(1)
        side.setMaximumWidth(300)
        split.addWidget(side)
        right = QSplitter(Qt.Vertical)
        vw = QWidget()
        vl = QHBoxLayout(vw)
        vl.setContentsMargins(0, 0, 0, 0)
        self.v1, self.v2 = Viewer3D(), Viewer3D()
        vl.addWidget(self.v1)
        vl.addWidget(self.v2)
        right.addWidget(vw)
        tabs = QTabWidget()
        self.table = MetricTable(export_name="dense_metrics.csv")
        tabs.addTab(self.table, "Metrics at tau")
        self.plot = PlotCanvas(figsize=(8, 2.6))
        tabs.addTab(self.plot, "Precision / recall / F vs tau")
        right.addWidget(tabs)
        right.setSizes([600, 280])
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        for w in (self.scene, self.pose):
            w.currentIndexChanged.connect(self.fill_methods)
        for w in (self.a, self.bb, self.colour, self.tau, self.size_cb):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.compare, self.surface, self.cams_gt, self.cams_sfm):
            w.toggled.connect(self.redraw)
        self.tau.currentIndexChanged.connect(self.fill_table)
        self.reset_btn.clicked.connect(lambda: [self._frame(v, self.cloud(cb.currentData())["points"])
                                                for v, cb in ((self.v1, self.a), (self.v2, self.bb))
                                                if cb.currentData() is not None])
        self.job.run_btn.clicked.connect(self.run_live)
        self.runner.finished.connect(self.on_live)
        self.fill_methods()

    # ------------------------------------------------------------------ selection
    def keys_for(self, scene: int, pose: str) -> list[str]:
        ks = [k for k, c in self.index.items() if c["scene"] == scene and (c["pose"] == pose or c["method"] == "sparse_sfm")]
        ks += [k for k, c in self.live_clouds.items() if c["scene"] == scene and c["pose"] == pose]
        rank = {m: i for i, m in enumerate(ORDER)}
        return sorted(ks, key=lambda k: (rank.get(self.info(k)["method"], 99), k))

    def info(self, key: str) -> dict:
        return self.live_clouds.get(key) or self.index[key]

    def fill_methods(self):
        scene, pose = self.scene.currentData(), self.pose.currentData()
        ks = self.keys_for(scene, pose)
        for cb, pref in ((self.a, ("patchmatch", "plane_sweep")), (self.bb, ("raft_ft_full",))):
            cb.blockSignals(True)
            cb.clear()
            for k in ks:
                c = self.info(k)
                cb.addItem(("[LIVE] " if k in self.live_clouds else "") + label(c["method"]), k)
            for p in pref:
                i = next((n for n in range(cb.count()) if self.info(cb.itemData(n))["method"] == p), -1)
                if i >= 0:
                    cb.setCurrentIndex(i)
                    break
            cb.blockSignals(False)
        self.scene_meta, self.scene_arr = self.ctx.bundle.scene(scene)
        self.fill_table()
        self.redraw()

    def cloud(self, key: str) -> dict:
        return self.live_clouds[key]["data"] if key in self.live_clouds else self.ctx.bundle.cloud(key)

    # ------------------------------------------------------------------ 3D
    def draw_one(self, v: Viewer3D, key: str):
        v.clear()
        if not v.ok or key is None:
            return
        c, info = self.cloud(key), self.info(key)
        P = c["points"]
        mode = self.colour.currentData()
        tau = self.tau.currentData() / 1000.0
        size = float(self.size_cb.currentData())
        if mode == "grey":
            g = c["grey"]
            v.points("cloud", P, rgb=np.repeat(g[:, None], 3, 1), size=size)
        elif mode == "error":
            v.points("cloud", P, scalars=np.minimum(np.abs(c["dist"]), 2 * tau), cmap="magma_r", clim=(0, 2 * tau),
                     size=size, scalar_title=f"dist [m] (clipped at 2 tau)")
        else:
            v.points("cloud", P, scalars=P[:, 2], cmap="viridis", size=size, scalar_title="z [m]")
        a = self.scene_arr
        if self.surface.isChecked():
            v.quads("surface", a["mesh"], opacity=0.22)
        K = a["K"]
        if self.cams_gt.isChecked():
            v.frustums("cams_gt", [K] * len(a["R_gt"]), a["R_gt"], a["t_gt"], color="#66bb6a", scale=0.25)
        if self.cams_sfm.isChecked():
            v.frustums("cams_sfm", [K] * len(a["R_sfm"]), a["R_sfm"], a["t_sfm"], color="#ffa726", scale=0.25,
                       mask=a["registered"])
        n = len(P)
        ok = float(np.mean(np.abs(c["dist"]) <= tau)) if n else math.nan
        v.text(f"{label(info['method'])}  ({'LIVE' if key in self.live_clouds else 'CACHED'})\n"
               f"scene {info['scene']}, {info['pose'].replace('_', ' ')} poses, {n:,} display points\n"
               f"display points within {tau * 1000:g} mm: {ok:.3f}")
        self._frame(v, P)

    @staticmethod
    def _frame(v, P):
        """Frame the cloud (robust extent), not the camera ring around it."""
        v.view("iso", around=np.percentile(P, [1, 99], axis=0) if len(P) else None, margin=0.05, zoom=1.5)

    def redraw(self):
        if not hasattr(self, "scene_arr"):
            return
        self.draw_one(self.v1, self.a.currentData())
        self.v2.setVisible(self.compare.isChecked())
        if self.compare.isChecked():
            self.draw_one(self.v2, self.bb.currentData())
        notes = []
        for k in (self.a.currentData(), self.bb.currentData() if self.compare.isChecked() else None):
            if k is None:
                continue
            c = self.info(k)
            notes.append(f"{label(c['method'])}: {c.get('source', 'live run')} — {c.get('note', '')}")
        self.src.set_cached(" | ".join(notes) + " Metrics in the table are those of the full evaluated clouds "
                                                "(results.csv), not of the display subsample.")

    # ------------------------------------------------------------------ tables / plots
    def fill_table(self):
        scene, pose, tau = self.scene.currentData(), self.pose.currentData(), self.tau.currentData()
        recs = [r for r in self.ctx.dense_records if r["scene"] == scene]
        rows = T.dense_table(recs, tau, pose, record_sets=METRIC_SETS)
        if pose != "sfm":
            rows += [r for r in T.dense_table(recs, tau, "sfm", record_sets=METRIC_SETS) if r["method"] == "sparse_sfm"]
        # Phase 4 and Phase 5 both evaluated plane sweep on the same scenes with identical settings: keep Phase 4.
        seen, out = set(), []
        for r in rows:
            key = (r["method"], r["scene"])
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
        for r in out:
            r["record set"] = SET_NOTE.get(r["source"].split(" ")[0], r["source"])
            r["method"] = label(r["method"])
        for k, c in self.live_clouds.items():
            if c["scene"] == scene and c["pose"] == pose:
                m = c["data"]["metrics"]
                out.append({"method": "[LIVE] " + label(c["method"]), "scene": scene, "pose": pose, "tau_mm": tau,
                            "precision": m.get(f"precision_{tau}mm"), "recall": m.get(f"recall_{tau}mm"),
                            "fscore": m.get(f"fscore_{tau}mm"), "accuracy_mean_m": m.get("accuracy_mean_m"),
                            "completeness_mean_m": m.get("completeness_mean_m"), "chamfer_m": m.get("chamfer_m"),
                            "num_points": m.get("num_points"), "record set": f"live ({c['data']['hardware']}, "
                                                                            f"{len(c['data']['views'])} views)",
                            "source": "live run"})
        cols = ["method", "record set", "precision", "recall", "fscore", "accuracy_mean_m", "completeness_mean_m",
                "chamfer_m", "num_points"]
        self.table.set_rows(out, cols, note=f"Scene {scene}, {pose.replace('_', ' ')} poses, tau = {tau} mm, fusion "
                                            "min_consistent = 2 (sparse SfM: no fusion). Precision = accuracy, recall = "
                                            "completeness w.r.t. observed true-surface samples.")
        fig = self.plot.clear()
        axs = fig.subplots(1, 3, sharey=True)
        for m in ORDER:
            d = T.dense_by_threshold(recs, m, scene, pose if m != "sparse_sfm" else "sfm", record_sets=METRIC_SETS)
            if not d["tau_mm"]:
                continue
            for ax, kind in zip(axs, ("precision", "recall", "fscore")):
                ax.plot(d["tau_mm"], d[kind], "o-", ms=3, color=method_color(m) if m != "sparse_sfm" else "#455a64",
                        label=label(m))
        for ax, kind in zip(axs, ("precision", "recall", "F-score")):
            ax.set_xscale("log")
            ax.set_xticks(T.TAUS_MM, [str(t) for t in T.TAUS_MM])
            ax.set_xlabel("tau [mm]")
            ax.set_title(kind)
            ax.axvline(tau, color="#999", lw=0.8, ls="--")
        axs[2].legend(loc="lower right", fontsize=7)
        self.plot.draw()

    def export_ply(self):
        k = self.a.currentData()
        if k is None:
            return
        c = self.cloud(k)
        path, _ = QFileDialog.getSaveFileName(self, "Export PLY", f"{k}.ply", "PLY (*.ply)")
        if path:
            write_ply(path, c["points"], c["grey"], c["dist"])

    # ------------------------------------------------------------------ live
    def run_live(self):
        self.job.started()
        self.runner.start("mv3d.app.live.dense:dense_job",
                          {"seed": self.scene.currentData(), "method": self.live_method.currentData(),
                           "pose": self.pose.currentData(), "views": self.live_views.currentData()})

    def on_live(self, res, wall):
        key = f"live::{res['seed']}::{res['method']}::{res['pose']}::{len(res['views'])}"
        self.live_clouds[key] = {"key": key, "scene": res["seed"], "method": res["method"], "pose": res["pose"],
                                 "source": f"live run, {res['hardware']}, {len(res['views'])} views",
                                 "note": f"wall {wall:.0f} s", "data": {**res, "grey": res["grey"]}}
        self.fill_methods()
        i = self.bb.findData(key)
        if i >= 0:
            self.bb.setCurrentIndex(i)

    def prepare_screenshot(self):
        self.colour.setCurrentIndex(0)

    def shutdown(self):
        for v in (getattr(self, "v1", None), getattr(self, "v2", None)):
            if v is not None:
                v.close()
