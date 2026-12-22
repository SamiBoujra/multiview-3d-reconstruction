"""Tab 1 - project overview: the pipeline, real inputs/outputs and headline measurements."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from mv3d.app.results import tables as T
from mv3d.app.results.catalog import method_label

from .. import style
from ..base import LabTab, kpi_row
from ..widgets import PlotCanvas, SourceLabel, Viewer3D, heading
from .dense import METRIC_SETS

STAGES = [("Images", "4  Sparse SfM", "Rendered views with exact geometry (Phase 3)"),
          ("Features", "3  Features & matching", "SIFT / ORB / SuperPoint (Phases 3, 6)"),
          ("Matching", "3  Features & matching", "ratio test, LightGlue, essential RANSAC"),
          ("Relative pose", "2  Camera geometry", "8-point / 5-point + RANSAC (Phase 1)"),
          ("Incremental SfM", "4  Sparse SfM", "PnP registration, triangulation (Phase 2)"),
          ("Bundle adjustment", "4  Sparse SfM", "Schur-complement LM, Cauchy loss (Phase 2)"),
          ("Dense depth", "5  Stereo & depth", "SGM, plane sweep, PatchMatch, RAFT-Stereo (Phases 4-6)"),
          ("Fusion", "6  Dense 3D", "multi-view consistency fusion (Phase 4)"),
          ("3D point cloud", "6  Dense 3D", "evaluated against the exact surfaces")]


def _pct(x: float) -> str:
    return "—" if not math.isfinite(x) else f"{100 * x:.1f} %"


class OverviewTab(LabTab):
    title = "1  Overview"

    def build(self):
        b = self.ctx.bundle
        self.outer.addWidget(heading(
            "Multi-view 3D reconstruction: classical geometry and learned stereo, measured on exact ground truth",
            "From images to a metric 3D point cloud with our own implementations of every geometric step, compared "
            "with pretrained and fine-tuned networks. Every number on this page is read from the saved experiment "
            "results in the demo bundle; hover a card for its source."))
        flow = QWidget()
        fl = QHBoxLayout(flow)
        fl.setContentsMargins(0, 4, 0, 4)
        fl.setSpacing(2)
        for k, (name, tab, tip) in enumerate(STAGES):
            btn = QPushButton(name)
            btn.setToolTip(f"{tip} — open '{tab.split('  ')[1]}'")
            btn.setObjectName("primary" if k in (0, len(STAGES) - 1) else "")
            btn.setMinimumHeight(38)
            btn.clicked.connect(lambda _=False, t=tab: self.window().goto(t))
            fl.addWidget(btn, 1)
            if k < len(STAGES) - 1:
                a = QLabel("→")
                a.setStyleSheet(f"color:{style.ACCENT}; font-size:15pt; background:transparent")
                fl.addWidget(a)
        self.outer.addWidget(flow)
        if b is None:
            self.missing("No demo bundle found. Build it with: python scripts/build_demo_bundle.py")
            return
        self.outer.addWidget(kpi_row(self.kpis()))
        split = QSplitter(Qt.Horizontal)
        self.img = PlotCanvas(figsize=(7, 5), toolbar=False)
        split.addWidget(self.img)
        self.viewer = Viewer3D()
        split.addWidget(self.viewer)
        split.setSizes([700, 600])
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        self.draw_images()
        self.draw_cloud()

    def kpis(self):
        b, out = self.ctx.bundle, []
        st = self.ctx.summary("phase6_stereo")
        if st:
            rows = {r["method"]: r for r in T.stereo_accuracy(st, "test", "all")}
            cl = [rows[m]["bad3_incl_missing"] for m in ("sgm_census", "sgm_zncc", "opencv_sgbm", "patchmatch")
                  if m in rows]
            ft = rows.get("raft_ft_full", {}).get("bad3_incl_missing", math.nan)
            out.append((_pct(ft), f"bad-3 incl. missing, fine-tuned RAFT-Stereo, synthetic test (SGM / SGBM / "
                                  f"PatchMatch: {_pct(min(cl))}–{_pct(max(cl))})", "phase6_stereo › accuracy › test|all (mean over pairs)"))
        recs = self.ctx.dense_records
        if recs:
            def f5(m, pose="ground_truth"):
                v = [r for r in T.dense_table(recs, 5, pose, record_sets=METRIC_SETS) if r["method"] == m]
                return [x.get("fscore", math.nan) for x in v]
            ft, pm = f5("raft_ft_full"), f5("patchmatch")
            if ft and pm:
                out.append((f"{np.median(ft):.3f}", f"dense F@5 mm, RAFT-FT depth fused (PatchMatch MVS "
                                                    f"{np.median(pm):.3f}); median of {len(ft)} scenes",
                            "results.csv of Phase 5 and Phase 6, true poses, min_consistent 2"))
            f2 = [r for r in T.dense_table(recs, 2, "ground_truth", record_sets=METRIC_SETS) if r["method"] in ("raft_ft_full", "patchmatch")]
            if f2:
                d = {m: np.median([r["fscore"] for r in f2 if r["method"] == m]) for m in ("raft_ft_full", "patchmatch")}
                out.append((f"{d['patchmatch']:.3f}", f"F@2 mm: PatchMatch MVS stays ahead (RAFT-FT {d['raft_ft_full']:.3f})",
                            "Phase 5/6 results.csv, true poses"))
        seeds = b.scene_seeds()
        if seeds:
            meta, _ = b.scene(seeds[0])
            m = meta["sfm"]["metrics"]
            out.append((f"{m['registered']}/{m['views']}", f"cameras registered by our SfM; median rotation error "
                                                          f"{m['rotation_err_deg_median']:.3f}°",
                        f"scene {seeds[0]}, recomputed with the recorded seed"))
        mt = self.ctx.summary("phase6_matching")
        sf = self.ctx.summary("phase6_sfm")
        if mt and sf:
            mr = {r["method"]: r for r in T.matching_table(mt, "same_ring_45deg")}
            sr = {r["method"]: r for r in T.sfm_table(sf)}
            if "superpoint_lightglue" in mr and "sift" in mr:
                out.append((f"{mr['superpoint_lightglue']['verified_correct_per_pair'] / mr['sift']['verified_correct_per_pair']:.1f}×",
                            f"more correct verified matches with SuperPoint+LightGlue (45°), yet SfM rotation error "
                            f"{sr['superpoint_lightglue']['rotation_err_deg_median']:.3f}° vs SIFT "
                            f"{sr['sift']['rotation_err_deg_median']:.3f}°",
                            "phase6_matching / phase6_sfm (median over 3 scenes)"))
        runs = b.training_runs()
        if runs:
            out.append((str(len(runs)), "training runs completed (RAFT-Stereo fine-tuned ×2, TinyStereo from "
                                        "scratch), 4000 steps each", "training/<run>.json (history.json)"))
        return out

    def draw_images(self):
        b = self.ctx.bundle
        fig = self.img.clear()
        fig.set_layout_engine("compressed")
        gs = fig.add_gridspec(2, 3)
        seeds = b.scene_seeds()
        if seeds:
            meta, a = b.scene(seeds[0])
            for k in range(2):
                ax = fig.add_subplot(gs[0, k])
                ax.imshow(a["images"][k * 2], cmap="gray")
                ax.set_title(f"input: view {meta['image_views'][k * 2]} of {meta['views']}\n(scene {seeds[0]})", fontsize=8)
                ax.set_axis_off()
        if b.has("matching/pair.npz"):
            z = b.npz("matching/pair.npz")
            ax = fig.add_subplot(gs[0, 2])
            ax.imshow(np.hstack([z["image_i"], z["image_j"]]), cmap="gray")
            m = "superpoint_lightglue" if "superpoint_lightglue::matches" in z.files else "sift"
            mm, inl = z[f"{m}::matches"], z[f"{m}::inliers"]
            ua, ub = z[f"{m}::kp_i"][mm[:, 0]], z[f"{m}::kp_j"][mm[:, 1]]
            w = z["image_i"].shape[1]
            for (x1, y1), (x2, y2), ok in list(zip(ua, ub, inl))[::3]:
                ax.plot([x1, x2 + w], [y1, y2], lw=0.4, color="#43a047" if ok else "#e53935")
            ax.set_title(f"{method_label(m)}\nverified (green) / rejected (red)", fontsize=8)
            ax.set_axis_off()
        pairs = b.stereo_pairs if b.has("stereo/pairs.json") else []
        if pairs:
            pid = pairs[0]["id"]
            a = b.stereo_pair(pid)
            gt = a["disparity"]
            lo, hi = np.nanpercentile(gt, [1, 99])
            for k, (m, t) in enumerate((("sgm_census", "SGM census (classical)"), ("raft_ft_full", "RAFT-Stereo FT (learned)"))):
                d = b.stereo_prediction(m, pid)
                if d is None:
                    continue
                ax = fig.add_subplot(gs[1, k])
                ax.imshow(d, cmap=style.DISP_CMAP, vmin=lo, vmax=hi)
                ax.set_title(f"{t}\ndisparity", fontsize=8)
                ax.set_axis_off()
            ax = fig.add_subplot(gs[1, 2])
            ax.imshow(gt, cmap=style.DISP_CMAP, vmin=lo, vmax=hi)
            ax.set_title(f"ground truth\n{pid}", fontsize=8)
            ax.set_axis_off()
        self.img.draw()

    def draw_cloud(self):
        b = self.ctx.bundle
        key = next((c["key"] for c in b.clouds_index if c["method"] == "raft_ft_full" and c["pose"] == "ground_truth"),
                   None) or (b.clouds_index[0]["key"] if b.clouds_index else None)
        if key is None or not self.viewer.ok:
            return
        c = b.cloud(key)
        info = next(x for x in b.clouds_index if x["key"] == key)
        _, a = b.scene(info["scene"])
        self.viewer.clear()
        self.viewer.points("cloud", c["points"], rgb=np.repeat(c["grey"][:, None], 3, 1), size=2)
        self.viewer.frustums("cams", [a["K"]] * len(a["R_gt"]), a["R_gt"], a["t_gt"], color="#4fc3f7", scale=0.22)
        self.viewer.text(f"output: {method_label(info['method'])} depth fused over 32 views (scene {info['scene']})")
        self.viewer.view("iso")
        self.src.set_cached(f"bundle @ {b.git_commit[:7]} ({b.manifest.get('created_utc', '')}); cloud: {info['source']}; "
                            f"images: re-rendered from the recorded seeds.")

    def shutdown(self):
        if hasattr(self, "viewer"):
            self.viewer.close()
