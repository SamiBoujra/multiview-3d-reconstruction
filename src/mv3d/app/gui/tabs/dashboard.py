"""Tab 7 - model benchmark dashboard over the saved Phase 4-6 results (every chart has its exact table)."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from mv3d.app.results import tables as T
from mv3d.app.results.catalog import METHODS, PARAMETERS, method_color, method_label, short_label

from ..base import LabTab
from ..widgets import MetricTable, PlotCanvas, SourceLabel, heading
from .dense import METRIC_SETS

STEREO = ("bm_zncc", "sgm_zncc", "sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow", "raft_middlebury",
          "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch")
LEARNED = ("raft_sceneflow", "raft_middlebury", "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch")
DENSE = ("plane_sweep", "patchmatch", "sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_full", "tiny_scratch")


class DashboardTab(LabTab):
    title = "7  Benchmark dashboard"

    def build(self):
        self.outer.addWidget(heading(
            "Model benchmark dashboard",
            "All values are read from the saved Phase 4-6 results. Hardware, resolution and evaluation subset are "
            "stated under each chart; CPU and GPU latencies are plotted with different markers and are not "
            "equivalent. The table below each chart holds the exact values (CSV export)."))
        self.st = self.ctx.summary("phase6_stereo")
        if not self.st:
            self.missing("The demo bundle has no Phase 6 stereo summary.")
            return
        row = QHBoxLayout()
        row.addWidget(QLabel("Chart:"))
        self.chart = QComboBox()
        self.charts = {
            "Accuracy vs latency (Pareto)": self.c_pareto, "Accuracy vs parameter count": self.c_params,
            "Accuracy vs GPU memory": self.c_memory, "Dense precision vs recall": self.c_pr,
            "Synthetic vs real (Middlebury)": self.c_real, "Unseen geometry / unseen texture": self.c_splits,
            "Fine-tuned vs pretrained": self.c_finetune, "Reconstruction F-score vs distance threshold": self.c_tau}
        for k in self.charts:
            self.chart.addItem(k)
        row.addWidget(self.chart, 1)
        self.metric_cb = QComboBox()
        self.metric_cb.addItem("bad-3 incl. missing", "bad3_incl_missing")
        self.metric_cb.addItem("EPE (mean over pairs)", "epe")
        self.metric_cb.addItem("bad-1", "bad1")
        row.addWidget(QLabel("Stereo metric:"))
        row.addWidget(self.metric_cb)
        self.tau = QComboBox()
        for t in T.TAUS_MM:
            self.tau.addItem(f"tau {t} mm", t)
        self.tau.setCurrentIndex(2)
        row.addWidget(QLabel("Dense threshold:"))
        row.addWidget(self.tau)
        self.outer.addLayout(row)
        split = QSplitter(Qt.Vertical)
        self.plot = PlotCanvas(figsize=(10, 4.4))
        split.addWidget(self.plot)
        self.table = MetricTable(export_name="dashboard.csv", digits=4)
        split.addWidget(self.table)
        split.setSizes([520, 300])
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        for w in (self.chart, self.metric_cb, self.tau):
            w.currentIndexChanged.connect(self.refresh)
        self.hw = self.ctx.bundle.hardware
        self.refresh()

    def refresh(self):
        fig = self.plot.clear()
        rows, note = self.charts[self.chart.currentText()](fig)
        self.plot.draw()
        self.table.set_rows(rows, note=note)
        self.src.set_cached(note)

    # ------------------------------------------------------------------ helpers
    def acc(self, split="test"):
        return {r["method"]: r for r in T.stereo_accuracy(self.st, split, "all")}

    def mlabel(self):
        return self.metric_cb.currentText()

    # ------------------------------------------------------------------ charts
    def c_pareto(self, fig):
        met = self.metric_cb.currentData()
        acc = self.acc()
        tim = T.timing(self.st)
        ax = fig.subplots()
        rows = []
        for dev, marker in (("cpu", "o"), ("cuda", "^")):
            pts = [(t["latency_median_s"], acc[t["method"]][met]) for t in tim if t["device"] == dev and t["method"] in acc]
            names = [t["method"] for t in tim if t["device"] == dev and t["method"] in acc]
            for (x, y), m in zip(pts, names):
                ax.scatter(x, y, marker=marker, s=60, color=method_color(m), edgecolor="black", lw=0.5, zorder=3)
                ax.annotate(f"{short_label(m)} ({'GPU' if dev == 'cuda' else 'CPU'})", (x, y), fontsize=7,
                            xytext=(5, 3), textcoords="offset points")
                rows.append({"method": method_label(m), "device": "GPU" if dev == "cuda" else "CPU",
                             "hardware": self.hw.get("gpu") if dev == "cuda" else self.hw.get("cpu"),
                             "latency_median_s": x, met: y, "pareto (same device)": False,
                             "source": f"phase6_stereo › timing › {m}@{dev}; accuracy › {m} › test|all"})
            front = T.pareto_front(pts)
            if front:
                fx = [pts[i][0] for i in front]
                fy = [pts[i][1] for i in front]
                ax.step(fx, fy, where="post", color="#455a64" if dev == "cpu" else "#00897b", lw=1, ls="--",
                        label=f"Pareto front, {'CPU' if dev == 'cpu' else 'GPU'} only")
                for i in front:
                    for r in rows:
                        if r["method"] == method_label(names[i]) and r["device"] == ("GPU" if dev == "cuda" else "CPU"):
                            r["pareto (same device)"] = True
        ax.set_xscale("log")
        ax.set_yscale("log" if met != "bad1" else "linear")
        ax.set_xlabel("latency per 640×480 pair, median [s] (log)")
        ax.set_ylabel(f"{self.mlabel()} — synthetic test split (120 pairs)")
        ax.scatter([], [], marker="o", color="grey", label="CPU timing")
        ax.scatter([], [], marker="^", color="grey", label="GPU timing")
        ax.legend(fontsize=7, loc="lower left")
        ax.set_title("Accuracy vs latency (lower-left is better); fronts computed separately per device")
        return rows, (f"Accuracy: synthetic test split, mean over 120 pairs (PatchMatch: 24 pairs). Latency: timing study "
                      f"on one pair (test/s800000_r0), CPU = {self.hw.get('cpu')}, GPU = {self.hw.get('gpu')} "
                      f"(torch {self.hw.get('torch')}). Source: phase6 stereo summary.json.")

    def c_params(self, fig):
        met = self.metric_cb.currentData()
        acc = self.acc()
        mb = {r["method"]: r for r in T.middlebury(self.st)}
        ax = fig.subplots()
        rows = []
        for m in LEARNED:
            if m not in acc:
                continue
            p = PARAMETERS[m]
            ax.scatter(p, acc[m][met], s=70, color=method_color(m), edgecolor="black", lw=0.5, label=method_label(m))
            if m in mb:
                ax.scatter(p, mb[m][met], s=70, marker="s", facecolor="none", edgecolor=method_color(m), lw=1.5)
            rows.append({"method": method_label(m), "parameters": p, f"{met} synthetic test": acc[m][met],
                         f"{met} Middlebury": mb.get(m, {}).get(met, math.nan),
                         "source": "catalog PARAMETERS (= timing study); phase6_stereo › accuracy / middlebury"})
        ax.set_xscale("log")
        ax.set_xlabel("parameters (log)")
        ax.set_ylabel(self.mlabel())
        ax.set_title("Accuracy vs parameter count: filled = synthetic test, open square = Middlebury (real)")
        ax.legend(fontsize=7)
        return rows, ("Learned models only (classical methods have no trained parameters). RAFT variants share the "
                      "architecture (11.1 M parameters); TinyStereo has 0.5 M.")

    def c_memory(self, fig):
        met = self.metric_cb.currentData()
        acc = self.acc()
        tim = {t["method"]: t for t in T.timing(self.st) if t["device"] == "cuda"}
        runs = self.ctx.bundle.training_runs()
        ax = fig.subplots()
        rows = []
        for m, t in tim.items():
            if m not in acc:
                continue
            ax.scatter(t["gpu_peak_mb"], acc[m][met], s=70, color=method_color(m), edgecolor="black", lw=0.5,
                       label=f"{method_label(m)} (inference)")
            tr = runs.get(m, {}).get("summary", {}).get("gpu_peak_mb", math.nan)
            if math.isfinite(tr):
                ax.scatter(tr, acc[m][met], s=70, marker="D", facecolor="none", edgecolor=method_color(m), lw=1.5,
                           label=f"{method_label(m)} (training)")
            rows.append({"method": method_label(m), "inference_gpu_peak_mb": t["gpu_peak_mb"],
                         "training_gpu_peak_mb": tr, met: acc[m][met],
                         "source": "phase6_stereo › timing (inference); training/<run>.json summary (training)"})
        ax.set_xscale("log")
        ax.set_xlabel("peak GPU memory allocated by PyTorch [MB] (log)")
        ax.set_ylabel(self.mlabel())
        ax.set_title("Accuracy vs GPU memory (inference: one 640×480 pair; training: batch 2 RAFT / 4 TinyStereo)")
        ax.legend(fontsize=7)
        return rows, (f"GPU: {self.hw.get('gpu')}. Only models with a GPU timing entry are shown "
                      "(the frozen-encoder and Middlebury RAFT checkpoints were not in the timing study).")

    def c_pr(self, fig):
        tau = self.tau.currentData()
        recs = self.ctx.dense_records
        ax = fig.subplots()
        rows = []
        for pose, marker in (("ground_truth", "o"), ("sfm", "^")):
            for r in T.dense_table(recs, tau, pose, record_sets=METRIC_SETS):
                if r["method"] == "sparse_sfm":
                    continue
                ax.scatter(r.get("recall"), r.get("precision"), marker=marker, s=60, color=method_color(r["method"]),
                           edgecolor="black", lw=0.5)
                rows.append({"method": method_label(r["method"]), "scene": r["scene"], "poses": pose,
                             "precision": r.get("precision"), "recall": r.get("recall"), "fscore": r.get("fscore"),
                             "source": r["source"]})
        for m in DENSE:
            ax.scatter([], [], color=method_color(m), label=method_label(m))
        ax.scatter([], [], marker="o", color="grey", label="true poses")
        ax.scatter([], [], marker="^", color="grey", label="SfM poses")
        rr = np.linspace(0.02, 1, 100)
        for f in (0.2, 0.4, 0.6, 0.8, 0.9):
            p = f * rr / (2 * rr - f)
            ok = (p > 0) & (p <= 1)
            ax.plot(rr[ok], p[ok], color="#cfd8dc", lw=0.8)
            ax.annotate(f"F={f}", (rr[ok][-1], p[ok][-1]), fontsize=6, color="#90a4ae")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(f"recall (completeness) at {tau} mm")
        ax.set_ylabel(f"precision (accuracy) at {tau} mm")
        ax.set_title("Dense reconstruction: precision vs recall per scene (grey: iso-F curves)")
        ax.legend(fontsize=7, ncol=2, loc="lower left")
        return rows, ("Fused clouds, fusion min_consistent = 2, scenes 4000 and 4001; Phase 4 (plane sweep), Phase 5 "
                      "(PatchMatch), Phase 6 (two-view stereo + fusion), Phase 6.5 (TinyStereo, new run).")

    def c_real(self, fig):
        met = self.metric_cb.currentData()
        acc = self.acc()
        mb = {r["method"]: r for r in T.middlebury(self.st)}
        ax = fig.subplots()
        rows = []
        for m in STEREO:
            if m not in acc or m not in mb:
                continue
            ax.scatter(acc[m][met], mb[m][met], s=70, color=method_color(m), edgecolor="black", lw=0.5,
                       label=method_label(m))
            rows.append({"method": method_label(m), f"{met} synthetic test": acc[m][met],
                         f"{met} Middlebury": mb[m][met], "Middlebury pairs": mb[m]["pairs"],
                         "source": "phase6_stereo › accuracy test|all; middlebury (mean over pairs)"})
        lim = [0, max(max(r[f"{met} synthetic test"] for r in rows), max(r[f"{met} Middlebury"] for r in rows)) * 1.05]
        ax.plot(lim, lim, color="#b0bec5", lw=0.8, ls="--")
        ax.set_xlabel(f"{self.mlabel()}, synthetic test split")
        ax.set_ylabel(f"{self.mlabel()}, Middlebury 2014 (real, quarter resolution)")
        ax.set_title("Synthetic vs real performance (diagonal: equal)")
        ax.legend(fontsize=7)
        return rows, ("Middlebury 2014 training pairs at quarter resolution (permission + citation; images not "
                      "redistributed). The pretrained RAFT row uses the grey-level input like every other method.")

    def c_splits(self, fig):
        met = self.metric_cb.currentData()
        splits = ("test", "test_geometry", "test_texture")
        data = {s: self.acc(s) for s in splits}
        mb = {r["method"]: r for r in T.middlebury(self.st)}
        ax = fig.subplots()
        ms = [m for m in STEREO if m in data["test"]]
        x = np.arange(len(ms))
        w = 0.2
        rows = []
        for k, (s, lab) in enumerate(zip(splits + ("middlebury",), ("test (seen generator)", "unseen geometry",
                                                                  "unseen texture", "Middlebury (real)"))):
            vals = [(data[s][m][met] if s in data and m in data[s] else mb.get(m, {}).get(met, math.nan)) for m in ms]
            ax.bar(x + (k - 1.5) * w, vals, w, label=lab)
            for m, v in zip(ms, vals):
                rows.append({"method": method_label(m), "split": s, met: v,
                             "source": f"phase6_stereo › {'middlebury' if s == 'middlebury' else 'accuracy › ' + s + '|all'}"})
        ax.set_xticks(x, [method_label(m).replace(" (", "\n(") for m in ms], fontsize=7)
        ax.set_ylabel(self.mlabel())
        ax.set_yscale("log")
        ax.set_title("Generalisation: unseen geometry, unseen texture and real images")
        ax.legend(fontsize=7)
        return rows, "Mean over pairs per split (test 120, test_geometry 60, test_texture 60, Middlebury 15 pairs)."

    def c_finetune(self, fig):
        splits = ("val", "test", "test_geometry", "test_texture")
        ms = ("raft_sceneflow", "raft_ft_frozen_encoder", "raft_ft_full")
        mb = {r["method"]: r for r in T.middlebury(self.st)}
        axs = fig.subplots(1, 2)
        rows = []
        x = np.arange(len(splits) + 1)
        for k, m in enumerate(ms):
            mean = [self.acc(s)[m]["epe"] for s in splits] + [mb[m]["epe"]]
            med = [self.acc(s)[m]["epe_median_pair"] for s in splits] + [math.nan]
            axs[0].bar(x + (k - 1) * 0.27, mean, 0.27, color=method_color(m), label=method_label(m))
            axs[1].bar(x[:-1] + (k - 1) * 0.27, med[:-1], 0.27, color=method_color(m), label=method_label(m))
            for s, a, b in zip(splits + ("middlebury",), mean, med):
                rows.append({"method": method_label(m), "split": s, "epe_mean": a, "epe_median_pair": b,
                             "source": "phase6_stereo › accuracy / middlebury"})
        axs[0].set_xticks(x, list(splits) + ["Middlebury"], fontsize=7)
        axs[1].set_xticks(x[:-1], splits, fontsize=7)
        axs[0].set_title("mean EPE over pairs [px] (dominated by a few failures)")
        axs[1].set_title("median per-pair EPE [px]")
        axs[0].set_yscale("log")
        axs[0].legend(fontsize=7)
        return rows, ("Fine-tuning lowers the median per-pair EPE on every split (by very different amounts, see table) but not the "
                      "mean on the test split (repeated-texture failures), and the fully fine-tuned model is worse on "
                      "Middlebury. val was used for checkpoint selection (optimistic).")

    def c_tau(self, fig):
        recs = self.ctx.dense_records
        ax = fig.subplots()
        rows = []
        for m in ("sparse_sfm",) + DENSE:
            per = []
            for scene in (4000, 4001):
                d = T.dense_by_threshold(recs, m, scene, "sfm" if m == "sparse_sfm" else "ground_truth",
                                         record_sets=METRIC_SETS)
                if d["tau_mm"]:
                    per.append(d)
                    for t, f, p, r in zip(d["tau_mm"], d["fscore"], d["precision"], d["recall"]):
                        rows.append({"method": method_label(m) if m in METHODS else "sparse SfM", "scene": scene,
                                     "tau_mm": t, "precision": p, "recall": r, "fscore": f,
                                     "source": "results.csv (Phase 4/5/6/6.5)"})
            if per:
                taus = per[0]["tau_mm"]
                f = np.nanmedian([p["fscore"] for p in per], axis=0)
                ax.plot(taus, f, "o-", color=method_color(m) if m in METHODS else "#455a64",
                        label=(method_label(m) if m in METHODS else "sparse SfM points") + f" ({len(per)} scenes)")
        ax.set_xscale("log")
        ax.set_xticks(T.TAUS_MM, [str(t) for t in T.TAUS_MM])
        ax.set_xlabel("distance threshold tau [mm]")
        ax.set_ylabel("F-score (median over scenes)")
        ax.set_title("Reconstruction accuracy at different thresholds (true poses; sparse SfM: estimated poses)")
        ax.legend(fontsize=7)
        return rows, "Thresholds evaluated in the saved runs: 1, 2, 5, 10, 20 mm. Fusion min_consistent = 2."
