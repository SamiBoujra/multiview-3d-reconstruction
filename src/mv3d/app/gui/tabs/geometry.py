"""Tab 2 - camera geometry (Phases 0-2): frustums, projection, distortion, epipolar geometry, triangulation,
pose estimation and the saved noise / outlier / camera-layout experiments."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QPushButton, QSpinBox,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)

from mv3d.app.live import geometry as G
from mv3d.app.results import tables as T

from ..base import LabTab, ThreadJob, submit
from ..widgets import MetricTable, PlotCanvas, SourceLabel, Viewer3D, heading

PARAMS = [  # name, label, min, max, step, default, decimals
    ("focal_px", "focal length [px]", 200, 2000, 50, 600, 0),
    ("baseline_m", "baseline [m]", 0.02, 3.0, 0.05, 0.5, 2),
    ("distance_m", "scene distance [m]", 1.0, 20.0, 0.5, 4.0, 1),
    ("sigma_px", "pixel noise sigma [px]", 0.0, 10.0, 0.25, 0.5, 2),
    ("outlier_fraction", "outlier fraction", 0.0, 0.8, 0.05, 0.1, 2),
    ("k1", "radial distortion k1", -0.5, 0.5, 0.02, 0.0, 3),
    ("k2", "radial distortion k2", -0.2, 0.2, 0.01, 0.0, 3),
    ("threshold_px", "RANSAC threshold [px]", 0.25, 10.0, 0.25, 2.0, 2),
]
CACHED = {  # saved Phase 1 sweeps: (study, task, metric, x) -> methods
    "Triangulation vs noise": ("noise", "triangulation", "point_rmse_m", "sigma_px", ("dlt", "midpoint", "dlt+lm")),
    "Relative pose vs noise": ("noise", "relative_pose", "rotation_deg", "sigma_px",
                               ("ours_8pt_linear", "ours_8pt+lm", "cv2_5pt_ransac", "cv2_5pt_usac_magsac")),
    "PnP vs noise": ("noise", "pnp", "rotation_deg", "sigma_px", ("ours_dlt", "ours_dlt+lm", "cv2_iterative", "cv2_sqpnp")),
    "Relative pose vs outliers": ("outliers", "relative_pose", "rotation_deg", "outlier_fraction",
                                  ("ours_non_robust", "ours_ransac", "cv2_5pt_ransac", "cv2_5pt_usac_magsac")),
    "PnP vs outliers": ("outliers", "pnp", "rotation_deg", "outlier_fraction",
                        ("ours_non_robust", "ours_ransac", "cv2_ransac")),
}


class GeometryTab(LabTab):
    title = "2  Camera geometry"

    def build(self):
        self.outer.addWidget(heading(
            "Camera geometry: projection, distortion, epipolar geometry, triangulation and pose",
            "Interactive runs call the project's own solvers (Phase 1): DLT triangulation with the true poses, "
            "8-point RANSAC relative pose with Sampson refinement, 6-point DLT PnP RANSAC with LM. These are live "
            "measurements on synthetic points (instant, CPU, available in both modes). The 'Saved experiments' view "
            "shows the Phase 1/2 sweeps."))
        split = QSplitter(Qt.Horizontal)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Rig and observations")
        form = QFormLayout(g)
        self.spin: dict[str, QDoubleSpinBox] = {}
        for name, lab, lo, hi, step, val, dec in PARAMS:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setValue(val)
            s.valueChanged.connect(self.schedule)
            self.spin[name] = s
            form.addRow(lab, s)
        self.npts = QSpinBox()
        self.npts.setRange(20, 2000)
        self.npts.setValue(300)
        self.npts.valueChanged.connect(self.schedule)
        form.addRow("points", self.npts)
        self.seed = QSpinBox()
        self.seed.setRange(0, 10_000)
        self.seed.valueChanged.connect(self.schedule)
        form.addRow("seed", self.seed)
        sl.addWidget(g)
        self.kpis = MetricTable(export_name="geometry_live.csv", digits=4)
        sl.addWidget(self.kpis, 1)
        g = QGroupBox("Live sweep (actual solvers, 5 seeds per value)")
        gl = QVBoxLayout(g)
        self.sweep_param = QComboBox()
        for k in G.SWEEPS:
            self.sweep_param.addItem(k)
        gl.addWidget(self.sweep_param)
        self.sweep_btn = QPushButton("Run sweep")
        self.sweep_btn.clicked.connect(self.run_sweep)
        gl.addWidget(self.sweep_btn)
        sl.addWidget(g)
        side.setMinimumWidth(380)
        side.setMaximumWidth(420)
        split.addWidget(side)
        self.views = QTabWidget()
        self.v3d = Viewer3D()
        self.views.addTab(self.v3d, "3D rig, rays, triangulation")
        self.img = PlotCanvas(figsize=(9, 4))
        self.views.addTab(self.img, "Image planes && epipolar lines")
        self.err = PlotCanvas(figsize=(9, 4))
        self.views.addTab(self.err, "Reprojection && triangulation error")
        self.dist = PlotCanvas(figsize=(9, 4))
        self.views.addTab(self.dist, "Lens distortion")
        self.sweep_plot = PlotCanvas(figsize=(9, 4))
        self.views.addTab(self.sweep_plot, "Live sweep")
        cw = QWidget()
        cl = QVBoxLayout(cw)
        self.cached_sel = QComboBox()
        for k in CACHED:
            self.cached_sel.addItem(k)
        self.cached_sel.addItem("Camera layouts (Phase 2)")
        self.cached_sel.currentIndexChanged.connect(self.draw_cached)
        cl.addWidget(self.cached_sel)
        self.cached_plot = PlotCanvas(figsize=(9, 3.4))
        cl.addWidget(self.cached_plot, 2)
        self.cached_table = MetricTable(export_name="phase1_sweep.csv", digits=5)
        cl.addWidget(self.cached_table, 1)
        self.views.addTab(cw, "Saved experiments (Phase 1/2)")
        split.addWidget(self.views)
        split.setStretchFactor(1, 1)
        self.outer.addWidget(split, 1)
        self.src = SourceLabel()
        self.outer.addWidget(self.src)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.run_once)
        self._busy = False
        self._again = False
        self.run_once()
        self.draw_cached()

    def params(self) -> dict:
        p = {k: s.value() for k, s in self.spin.items()}
        p["num_points"] = self.npts.value()
        p["seed"] = self.seed.value()
        return p

    def schedule(self):
        self.timer.start()

    def run_once(self):
        if self._busy:
            self._again = True
            return
        self._busy = True
        job = ThreadJob(G.two_view_experiment, **self.params())
        job.signals.done.connect(self.show_result)
        job.signals.error.connect(lambda e: self.src.setText("error: " + e.strip().splitlines()[-1]))
        submit(job)

    def show_result(self, r):
        self._busy = False
        if self._again:
            self._again = False
            self.run_once()
        self.r = r
        rows = [("triangulation RMSE (inlier points)", r["tri_rmse_inliers_m"], "m"),
                ("median triangulation angle", r["tri_angle_deg_median"], "deg"),
                ("relative pose: rotation error", r["rel_rot_err_deg"], "deg"),
                ("relative pose: translation direction error", r["rel_trans_dir_err_deg"], "deg"),
                ("RANSAC inlier precision", r["inlier_precision"], ""),
                ("RANSAC inlier recall", r["inlier_recall"], ""),
                ("PnP: rotation error", r["pnp_rot_err_deg"], "deg"),
                ("PnP: centre error", r["pnp_center_err_m"], "m"),
                ("PnP: reprojection RMS (inliers)", r["pnp_reproj_rms_inliers_px"], "px"),
                ("time: triangulation", r["time_triangulation_ms"], "ms"),
                ("time: relative pose", r["time_relative_pose_ms"], "ms"),
                ("time: PnP", r["time_pnp_ms"], "ms")]
        self.kpis.set_rows([{"quantity": a, "value": float(b), "unit": c, "source": "live run (this machine, CPU)"}
                            for a, b, c in rows], note=f"LIVE · {r['params']['num_points']} points")
        self.kpis.stretch(0)
        self.draw_3d()
        self.draw_images()
        self.draw_errors()
        self.draw_distortion()
        self.src.set_live("two_view_experiment(" + ", ".join(f"{k}={v:g}" for k, v in r["params"].items()) + ")")

    def draw_3d(self):
        v, r = self.v3d, self.r
        if not v.ok:
            return
        v.clear()
        cams = r["cams"]
        K = cams[0].intrinsics.K
        v.frustums("cams", [K, K], [c.R_cw for c in cams], [c.t_cw for c in cams], color="#4fc3f7",
                   scale=0.15 * r["params"]["distance_m"])
        out = r["is_outlier"]
        v.points("gt", r["X"], color="#9e9e9e", size=3)
        err = np.linalg.norm(r["X_tri"] - r["X"], axis=1)
        ok = ~out & np.all(np.isfinite(r["X_tri"]), axis=1)
        v.points("tri", r["X_tri"][ok], scalars=err[ok], cmap="plasma", size=5,
                 scalar_title="error [m]")
        idx = np.flatnonzero(ok)[:25]
        for k, c in enumerate(cams):
            v.lines(f"rays{k}", np.repeat(c.center[None], len(idx), 0), r["X_tri"][idx], color="#ffca28", width=1,
                    opacity=0.6)
        v.text("grey: true points · coloured: triangulated (inliers) · yellow: rays of 25 points")
        v.view("iso")

    def draw_images(self):
        r = self.r
        fig = self.img.clear()
        axs = fig.subplots(1, 2)
        uv, out, inl = r["uv"], r["is_outlier"], r["inliers"]
        for k, ax in enumerate(axs):
            ax.scatter(*uv[~out, k].T, s=5, c="#1e88e5", label="inlier observations")
            ax.scatter(*uv[out, k].T, s=7, c="#e53935", marker="x", label="outliers (view 2 replaced)")
            ax.set_xlim(0, G.WIDTH)
            ax.set_ylim(G.HEIGHT, 0)
            ax.set_aspect("equal")
            ax.set_title(f"camera {k + 1} image plane (640 × 480 px)")
        F = r["F_est"]
        sel = np.flatnonzero(inl)[:12]
        xs = np.array([0, G.WIDTH])
        for i in sel:
            x1 = np.r_[uv[i, 0], 1.0]
            for FF, style_, col in ((F, "-", "#43a047"), (r["F_gt"], ":", "#6d4c41")):
                if FF is None:
                    continue
                l = FF @ x1
                if abs(l[1]) > 1e-12:
                    axs[1].plot(xs, -(l[0] * xs + l[2]) / l[1], style_, color=col, lw=0.8)
        axs[1].plot([], [], "-", color="#43a047", label="epipolar lines, estimated F")
        axs[1].plot([], [], ":", color="#6d4c41", label="epipolar lines, true F")
        axs[1].legend(loc="lower left", fontsize=7)
        self.img.draw()

    def draw_errors(self):
        r = self.r
        fig = self.err.clear()
        a, b = fig.subplots(1, 2)
        rep = r["reproj_err_px"][~r["is_outlier"]].ravel()
        a.hist(rep[np.isfinite(rep)], bins=40, color="#1e88e5")
        a.set_xlabel("reprojection error of triangulated inliers [px]")
        a.set_title(f"reprojection error (sigma = {r['params']['sigma_px']:g} px)")
        b.hist(1000 * r["tri_err_inliers_m"], bins=40, color="#7e57c2")
        b.set_xlabel("3D error [mm]")
        b.set_title("triangulation error, true poses")
        self.err.draw()

    def draw_distortion(self):
        p = self.params()
        d = G.distortion_grid(p["k1"], p["k2"], p["focal_px"])
        fig = self.dist.clear()
        ax = fig.subplots()
        n = d["n"]
        gr, ds = d["grid"].reshape(n, n, 2), d["distorted"].reshape(n, n, 2)
        for k in range(n):
            ax.plot(gr[k, :, 0], gr[k, :, 1], color="#b0bec5", lw=0.8)
            ax.plot(gr[:, k, 0], gr[:, k, 1], color="#b0bec5", lw=0.8)
            ax.plot(ds[k, :, 0], ds[k, :, 1], color="#e53935", lw=1)
            ax.plot(ds[:, k, 0], ds[:, k, 1], color="#e53935", lw=1)
        ax.set_xlim(-80, G.WIDTH + 80)
        ax.set_ylim(G.HEIGHT + 80, -80)
        ax.set_aspect("equal")
        ax.set_title(f"Brown-Conrady k1 = {p['k1']:g}, k2 = {p['k2']:g}: ideal grid (grey) and its distorted image (red); "
                     f"undistortion round trip max error {d['roundtrip_err_px'].max():.2e} px", fontsize=9)
        self.dist.draw()

    def run_sweep(self):
        self.sweep_btn.setEnabled(False)
        self.sweep_btn.setText("running…")
        base = self.params()
        base.pop("seed")
        job = ThreadJob(G.sweep, self.sweep_param.currentText(), base, 5)
        job.signals.done.connect(self.show_sweep)
        job.signals.error.connect(lambda e: self.sweep_btn.setText("failed"))
        submit(job)

    def show_sweep(self, s):
        self.sweep_btn.setEnabled(True)
        self.sweep_btn.setText("Run sweep")
        fig = self.sweep_plot.clear()
        axs = fig.subplots(1, 3)
        x = s["values"]
        axs[0].plot(x, s["tri_rmse_inliers_m"], "o-")
        axs[0].set_title("triangulation RMSE [m]")
        axs[1].plot(x, s["rel_rot_err_deg"], "o-", label="relative pose")
        axs[1].plot(x, s["pnp_rot_err_deg"], "s-", label="PnP")
        axs[1].set_title("rotation error [deg]")
        axs[1].legend()
        axs[2].plot(x, s["rel_trans_dir_err_deg"], "o-")
        axs[2].set_title("translation direction error [deg]")
        for ax in axs:
            ax.set_xlabel(s["param"])
            ax.set_yscale("symlog", linthresh=1e-4)
        fig.suptitle(f"LIVE sweep of {s['param']} (median of {s['trials']} seeds; other parameters as set)", fontsize=9)
        self.sweep_plot.draw()
        self.views.setCurrentWidget(self.sweep_plot)

    def draw_cached(self):
        recs = self.ctx.summary("phase1")
        key = self.cached_sel.currentText()
        fig = self.cached_plot.clear()
        ax = fig.subplots()
        if key.startswith("Camera layouts"):
            p2 = self.ctx.summary("phase2")
            if not p2:
                return
            rows = [r for r in p2["summary"] if r["study"] == "layouts"]
            self.cached_table.set_rows([{k: r.get(k) for k in ("method", "layout", "metric", "median", "mean", "n")}
                                        | {"source": "phase2 summary › layouts"} for r in rows],
                                       note="Phase 2 camera-layout study (single ring of 8/16 vs two rings of 16); "
                                            "median over trials. Source: outputs/experiments/phase2/summary.json")
            lay = sorted({r["layout"] for r in rows})
            vals = [next((r["median"] for r in rows if r["layout"] == l and r["method"] == "known_poses_dlt+lm"
                          and r["metric"] == "point_rmse_m"), math.nan) for l in lay]
            ax.bar(lay, np.array(vals) * 1000, color="#7e57c2")
            ax.set_ylabel("point RMSE with known poses [mm]")
            ax.set_title("Phase 2: triangulation accuracy by camera layout")
            self.cached_plot.draw()
            return
        if not recs:
            return
        study, task, metric, x, methods = CACHED[key]
        rows = [r for r in recs["summary"] if r["study"] == study and r["task"] == task and r["metric"] == metric]
        for m in methods:
            xs, ys = T.series(rows, x, "median", method=m)
            if xs:
                ax.plot(xs, ys, "o-", label=m, ms=4)
        ax.set_xlabel(x)
        ax.set_ylabel(f"{metric} (median)")
        ax.set_yscale("log")
        ax.set_title(f"Phase 1 (saved): {key}")
        ax.legend()
        self.cached_plot.draw()
        self.cached_table.set_rows([{k: r.get(k) for k in ("method", x, "median", "mean", "p90", "n", "n_failed")}
                                    | {"source": f"phase1 summary › {study}/{task}/{metric}"} for r in rows
                                    if r["method"] in methods],
                                   note="Saved Phase 1 results (outputs/experiments/phase1/summary.json); "
                                        "statistics over trials and camera pairs.")
