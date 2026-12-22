"""Tab 9 - training runs and MLflow: curves, schedules, checkpoint selection, hyperparameters, data splits."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget

from mv3d.app.results.catalog import METHODS, TRAINING_RUNS, method_color, method_label

from ..base import LabTab, kpi_row
from ..widgets import MetricTable, PlotCanvas, SourceLabel, heading

COMPONENTS = [
    ("SuperPoint", "pretrained only (Magic Leap weights, non-commercial research licence)", "matching (Phase 6)"),
    ("LightGlue", "pretrained only (authors' weights, Apache-2.0)", "matching (Phase 6)"),
    ("RAFT-Stereo, SceneFlow weights", "pretrained only (authors, MIT)", "stereo baseline"),
    ("RAFT-Stereo, Middlebury weights", "pretrained only (authors' fine-tune, MIT)", "stereo baseline"),
    ("RAFT-Stereo, frozen encoder", "fine-tuned in this project (4000 steps)", "outputs/training/raft_ft_frozen_encoder"),
    ("RAFT-Stereo, full", "fine-tuned in this project (4000 steps)", "outputs/training/raft_ft_full"),
    ("TinyStereo", "designed and trained from scratch in this project (4000 steps)", "outputs/training/tiny_scratch"),
]


class TrainingTab(LabTab):
    title = "9  Training & MLflow"

    def build(self):
        self.outer.addWidget(heading(
            "Training runs (Phase 6)",
            "Real training runs, read from each run's history.json and the MLflow tracking database. Validation "
            "every 500 steps on 60 pairs; the checkpoint with the lowest validation EPE (best.pth) is the one "
            "evaluated everywhere else."))
        b = self.ctx.bundle
        self.runs = b.training_runs() if b else {}
        if not self.runs:
            self.missing("No training histories in the demo bundle.")
            return
        self.ml = b.mlflow()
        self.outer.addWidget(kpi_row([
            (f"{h['summary']['best_val_epe']:.3f} px",
             f"{method_label(r)}: best validation EPE at step {self.best_step(h)}",
             f"training/{r}.json › summary.best_val_epe") for r, h in self.runs.items()]))
        row = QHBoxLayout()
        row.addWidget(QLabel("Run:"))
        self.run = QComboBox()
        self.run.addItem("all runs (overlay)", None)
        for r in self.runs:
            self.run.addItem(method_label(r), r)
        row.addWidget(self.run)
        row.addStretch(1)
        self.outer.addLayout(row)
        split = QSplitter(Qt.Vertical)
        self.plot = PlotCanvas(figsize=(11, 4.6))
        split.addWidget(self.plot)
        tabs = QTabWidget()
        self.t_sum = MetricTable(export_name="training_summary.csv", digits=4)
        tabs.addTab(self.t_sum, "Run summary")
        self.t_params = MetricTable(export_name="training_hyperparameters.csv")
        tabs.addTab(self.t_params, "Hyperparameters (MLflow)")
        self.t_data = MetricTable(export_name="dataset_splits.csv", digits=3)
        tabs.addTab(self.t_data, "Dataset splits")
        comp = QTextBrowser()
        comp.setHtml("<h3>What was trained here, and what was not</h3><table cellpadding=4>"
                     + "".join(f"<tr><td><b>{a}</b></td><td>{b_}</td><td>{c}</td></tr>" for a, b_, c in COMPONENTS)
                     + "</table>")
        tabs.addTab(comp, "Pretrained vs trained here")
        split.addWidget(tabs)
        split.setSizes([500, 300])
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        self.run.currentIndexChanged.connect(self.draw)
        self.fill_tables()
        self.draw()

    @staticmethod
    def best_step(h) -> int:
        v = h["history"]["val"]
        k = int(np.nanargmin([e["val_epe"] for e in v]))
        return int(v[k]["step"])

    def draw(self):
        sel = self.run.currentData()
        runs = {r: h for r, h in self.runs.items() if sel is None or r == sel}
        fig = self.plot.clear()
        axs = fig.subplots(1, 4)
        for r, h in runs.items():
            tr, va = h["history"]["train"], h["history"]["val"]
            c = method_color(r)
            st = [e["step"] for e in tr]
            axs[0].plot(st, [e["train_loss"] for e in tr], color=c, lw=1, label=method_label(r))
            axs[1].plot(st, [e["train_epe"] for e in tr], color=c, lw=1)
            vs = [e["step"] for e in va]
            ve = [e["val_epe"] for e in va]
            axs[2].plot(vs, ve, "o-", color=c, ms=3)
            k = int(np.nanargmin(ve))
            axs[2].scatter([vs[k]], [ve[k]], s=120, facecolor="none", edgecolor=c, lw=2)
            axs[3].plot(st, [e["lr"] for e in tr], color=c, lw=1)
        axs[0].set_title("training loss (sequence loss)")
        axs[1].set_title("training EPE [px] (crops, augmented)")
        axs[2].set_title("validation EPE [px]; circle = best.pth")
        axs[3].set_title("learning rate (one-cycle)")
        for ax in axs:
            ax.set_yscale("log")
        for ax in axs:
            ax.set_xlabel("step")
        axs[0].legend(fontsize=7)
        self.plot.draw()
        self.src.set_cached("training/<run>.json = outputs/training/<run>/history.json (logged every 10 steps; "
                            "validation every 500); hyperparameters from outputs/mlflow/mlflow.db (experiment "
                            "phase6_stereo).")

    def fill_tables(self):
        rows = []
        for r, h in self.runs.items():
            s = h["summary"]
            mr = self.ml.get("runs", {}).get(r, {})
            dur = (mr.get("end_time_ms", 0) - mr.get("start_time_ms", 0)) / 1000 if mr.get("end_time_ms") else math.nan
            rows.append({"run": method_label(r), "trained": METHODS[r].training, "steps": s["steps"],
                         "best_val_epe": s["best_val_epe"], "best_step": self.best_step(h),
                         "params_total": s["params_total"], "params_trainable": s["params_trainable"],
                         "params_frozen": s["params_frozen"], "gpu_peak_mb": s["gpu_peak_mb"],
                         "train_time_s (wall clock)": s["train_time_s"], "mlflow_duration_s": dur,
                         "mlflow_status": mr.get("status", "—"), "mlflow_run_id": mr.get("run_id", "—"),
                         "source": f"training/{r}.json › summary; training/mlflow.json"})
        self.t_sum.set_rows(rows, note="Wall-clock training time of the full fine-tune includes ~4.5 h of laptop sleep "
                                       "(Phase 6 report, section 9); compute time ≈ 4300 s.")
        prow = []
        names = sorted({k for r in self.ml.get("runs", {}).values() for k in r.get("params", {})})
        for k in names:
            prow.append({"parameter": k, **{method_label(r): self.ml["runs"][r]["params"].get(k, "")
                                            for r in TRAINING_RUNS if r in self.ml.get("runs", {})},
                         "source": "MLflow params"})
        self.t_params.set_rows(prow, note=f"{len(names)} logged parameters per run (MLflow).")
        ds = self.ml.get("dataset", {})
        drows = []
        for k, s in ds.get("splits", {}).items():
            drows.append({"split": k, "family": s["family"], "pairs": s["pairs"], "scenes": s["scenes"],
                          **{f"frac_{c}": v for c, v in s.get("mean_class_fractions", {}).items()},
                          "median max disparity [px]": s.get("disparity_max_px_median"),
                          "source": "data/neural_stereo/stereo_v1/manifest.json"})
        self.t_data.set_rows(drows, note=f"Dataset {ds.get('name')} ({ds.get('num_pairs')} pairs), generated at "
                                         f"commit {str(ds.get('generator_git_commit'))[:7]}; train / val used for "
                                         "training and checkpoint selection, test splits never seen in training.")
