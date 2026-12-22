"""Reusable widgets: Matplotlib canvas, metric table with provenance and CSV export, 3D viewer, job panel."""

from __future__ import annotations

import html
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
                               QProgressBar, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from mv3d.app.results.tables import fmt, write_csv

from . import style


# ----------------------------------------------------------------------------- labels
def badge(kind: str) -> QLabel:
    """``CACHED`` (saved experiment result) or ``LIVE`` (computed now) marker."""
    lab = QLabel(kind)
    lab.setObjectName("badge_" + kind.lower())
    lab.setAlignment(Qt.AlignCenter)
    lab.setFixedHeight(20)
    return lab


class SourceLabel(QLabel):
    """One line naming where the numbers on screen come from."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setObjectName("source")
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def set_cached(self, text: str) -> None:
        self.setText(f"<span style='color:{style.CACHED}'><b>CACHED</b></span> &nbsp;{html.escape(text)}")

    def set_live(self, text: str) -> None:
        self.setText(f"<span style='color:{style.LIVE}'><b>LIVE</b></span> &nbsp;{html.escape(text)}")


def heading(text: str, sub: str | None = None) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 4)
    lay.setSpacing(2)
    t = QLabel(text)
    t.setObjectName("h1")
    lay.addWidget(t)
    if sub:
        s = QLabel(sub)
        s.setObjectName("sub")
        s.setWordWrap(True)
        lay.addWidget(s)
    return w


def hline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setObjectName("hline")
    return f


# ----------------------------------------------------------------------------- matplotlib
class PlotCanvas(QWidget):
    def __init__(self, parent=None, figsize=(6, 4), toolbar: bool = True):
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        if toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.toolbar.setIconSize(self.toolbar.iconSize() * 0.8)
            lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)

    def clear(self):
        self.figure.clear()
        return self.figure

    def draw(self):
        self.canvas.draw_idle()


# ----------------------------------------------------------------------------- tables
class MetricTable(QWidget):
    """A table of ``list[dict]`` rows; the ``source`` column becomes a tooltip; CSV export of the exact
    values (full precision, not the rounded display)."""

    def __init__(self, parent=None, export_name: str = "table.csv", digits: int = 3):
        super().__init__(parent)
        self.rows: list[dict] = []
        self.columns: list[str] = []
        self.export_name, self.digits = export_name, digits
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        self.btn = QPushButton("Export CSV")
        self.btn.clicked.connect(self.export)
        self.note = QLabel("")
        self.note.setObjectName("source")
        self.note.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(self.note, 1)
        top.addWidget(self.btn)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.table)

    def set_rows(self, rows: Sequence[dict], columns: Sequence[str] | None = None,
                 headers: dict[str, str] | None = None, note: str = "") -> None:
        self.rows = list(rows)
        self.columns = list(columns) if columns else [k for k in (rows[0] if rows else {}) if k != "source"]
        self.note.setText(note)
        t = self.table
        t.setSortingEnabled(False)
        t.clear()
        t.setRowCount(len(self.rows))
        t.setColumnCount(len(self.columns))
        t.setHorizontalHeaderLabels([(headers or {}).get(c, c) for c in self.columns])
        for i, r in enumerate(self.rows):
            for j, c in enumerate(self.columns):
                v = r.get(c, "")
                it = QTableWidgetItem()
                if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                    fv = float(v)
                    it.setData(Qt.DisplayRole, fmt(fv, self.digits) if not math.isfinite(fv) or isinstance(v, float)
                               else str(v))
                    it.setData(Qt.UserRole, fv)
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                else:
                    it.setData(Qt.DisplayRole, str(v))
                if "source" in r:
                    it.setToolTip(f"Source: {r['source']}\nExact value: {v!r}")
                t.setItem(i, j, it)
        t.setSortingEnabled(True)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)

    def stretch(self, col: int) -> None:
        """Let column ``col`` take the free width (the others keep their content width)."""
        h = self.table.horizontalHeader()
        h.setStretchLastSection(False)
        h.setSectionResizeMode(col, QHeaderView.Stretch)

    def export(self, path: str | None = None) -> Path | None:
        if not self.rows:
            return None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export CSV", self.export_name, "CSV (*.csv)")
            if not path:
                return None
        return write_csv(self.rows, path)


# ----------------------------------------------------------------------------- job panel
class JobPanel(QWidget):
    """Run / Cancel buttons, progress bar and status line for one :class:`JobRunner`."""

    def __init__(self, runner, run_text: str = "Run live", parent=None):
        super().__init__(parent)
        self.runner = runner
        self.run_btn = QPushButton(run_text)
        self.run_btn.setObjectName("primary")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.status = QLabel("idle")
        self.status.setObjectName("source")
        self.status.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        row = QHBoxLayout()
        row.addWidget(self.run_btn, 2)
        row.addWidget(self.cancel_btn, 1)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        self.cancel_btn.clicked.connect(runner.cancel)
        runner.progress.connect(self._progress)
        runner.finished.connect(lambda *_: self._done("done"))
        runner.failed.connect(lambda msg: self._done("failed: " + msg.strip().splitlines()[-1][:160]))
        runner.cancelled.connect(lambda: self._done("cancelled"))

    def started(self):
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.bar.setValue(0)

    def _progress(self, frac: float, msg: str):
        self.bar.setValue(int(1000 * frac))
        self.status.setText(msg)

    def _done(self, msg: str):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.bar.setValue(1000 if msg == "done" else 0)
        self.status.setText(msg)


# ----------------------------------------------------------------------------- 3D viewer
def pyvista_available() -> bool:
    if os.environ.get("MV3D_NO_3D"):
        return False
    try:
        import pyvista  # noqa: F401
        import pyvistaqt  # noqa: F401
    except ImportError:
        return False
    return True


class Viewer3D(QWidget):
    """PyVista/VTK interactive view (rotate, zoom, pan) with a text fallback when VTK is unavailable."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = None
        if pyvista_available():
            import pyvista as pv
            from pyvistaqt import QtInteractor

            pv.global_theme.allow_empty_mesh = True
            self.plotter = QtInteractor(self)
            self.plotter.set_background("#1b2330", top="#3a4658")
            lay.addWidget(self.plotter.interactor)
        else:
            lab = QLabel("3D view unavailable: install the GUI extra (pip install -e .[gui]) for PyVista/VTK.")
            lab.setAlignment(Qt.AlignCenter)
            lab.setWordWrap(True)
            lay.addWidget(lab)
        self.layers: dict[str, Any] = {}

    @property
    def ok(self) -> bool:
        return self.plotter is not None

    def clear(self):
        if self.ok:
            self.plotter.clear()
            self.plotter.add_axes(line_width=2, labels_off=False)
        self.layers.clear()

    def points(self, name: str, P: np.ndarray, scalars: np.ndarray | None = None, rgb: np.ndarray | None = None,
               cmap: str = "viridis", clim=None, size: float = 2.0, color: str | None = None,
               scalar_title: str | None = None, opacity: float = 1.0):
        if not self.ok or P is None or len(P) == 0:
            return
        import pyvista as pv

        cloud = pv.PolyData(np.asarray(P, np.float32))
        kw: dict[str, Any] = dict(point_size=size, render_points_as_spheres=False, opacity=opacity, name=name)
        if rgb is not None:
            cloud["rgb"] = np.asarray(rgb, np.uint8)
            kw |= dict(scalars="rgb", rgb=True)
        elif scalars is not None:
            cloud["s"] = np.asarray(scalars, np.float32)
            kw |= dict(scalars="s", cmap=cmap, clim=clim,
                       scalar_bar_args={"title": scalar_title or "", "vertical": True, "position_x": 0.88,
                                        "position_y": 0.1, "height": 0.7, "color": "white", "fmt": "%.3g"})
        else:
            kw["color"] = color or "white"
        self.layers[name] = self.plotter.add_mesh(cloud, **kw)

    def frustums(self, name: str, Ks, Rs, ts, color: str = "#4fc3f7", scale: float = 0.25, width: int = 640,
                 height: int = 480, line_width: float = 1.5, mask: Sequence[bool] | None = None):
        if not self.ok:
            return
        import pyvista as pv

        pts, lines = [], []
        for k, (K, R, t) in enumerate(zip(Ks, Rs, ts)):
            if mask is not None and not mask[k]:
                continue
            C = -R.T @ t
            Kinv = np.linalg.inv(K)
            corners = np.array([[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1], [0, height - 1, 1]], float)
            dirs = (Kinv @ corners.T).T
            dirs = dirs / dirs[:, 2:3] * scale
            W = (R.T @ dirs.T).T + C
            b = len(pts)
            pts += [C, *W]
            for a, c in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
                lines += [2, b + a, b + c]
        if not pts:
            return
        poly = pv.PolyData(np.array(pts, np.float32))
        poly.lines = np.array(lines)
        self.layers[name] = self.plotter.add_mesh(poly, color=color, line_width=line_width, name=name)

    def quads(self, name: str, quads: np.ndarray, color: str = "#c8d0da", opacity: float = 0.25,
              show_edges: bool = False):
        if not self.ok:
            return
        import pyvista as pv

        Q = np.asarray(quads, np.float32).reshape(-1, 3)
        faces = np.hstack([[4, 4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3] for i in range(len(quads))])
        mesh = pv.PolyData(Q, faces)
        self.layers[name] = self.plotter.add_mesh(mesh, color=color, opacity=opacity, show_edges=show_edges,
                                                  name=name)

    def lines(self, name: str, A: np.ndarray, B: np.ndarray, color: str = "#ffca28", width: float = 1.0,
              opacity: float = 1.0):
        if not self.ok or len(A) == 0:
            return
        import pyvista as pv

        P = np.concatenate([A, B]).astype(np.float32)
        n = len(A)
        poly = pv.PolyData(P)
        poly.lines = np.column_stack([np.full(n, 2), np.arange(n), np.arange(n) + n]).ravel()
        self.layers[name] = self.plotter.add_mesh(poly, color=color, line_width=width, opacity=opacity, name=name)

    def set_visible(self, name: str, on: bool):
        a = self.layers.get(name)
        if a is not None:
            a.SetVisibility(bool(on))
            self.plotter.render()

    def text(self, s: str):
        if self.ok:
            self.plotter.add_text(s, position="upper_left", font_size=9, color="white", name="caption")

    def view(self, kind: str = "iso", around: np.ndarray | None = None, margin: float = 0.15, zoom: float = 1.0):
        """Standard view; ``around`` (N, 3): frame these points instead of everything drawn; ``zoom`` > 1 closer."""
        if not self.ok:
            return
        {"iso": self.plotter.view_isometric, "top": self.plotter.view_xy, "front": self.plotter.view_xz}[kind]()
        if around is not None and len(around):
            lo, hi = np.min(around, 0), np.max(around, 0)
            pad = margin * float(np.max(hi - lo))
            self.plotter.reset_camera(bounds=[lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, lo[2] - pad,
                                              hi[2] + pad])
        else:
            self.plotter.reset_camera()
        if zoom != 1.0:
            self.plotter.camera.zoom(zoom)

    def render(self):
        if self.ok:
            self.plotter.render()

    def screenshot(self, path: str | Path, scale: int = 1):
        if self.ok:
            self.plotter.screenshot(str(path), scale=scale)

    def close(self):
        if self.ok:
            self.plotter.close()


def write_ply(path: str | Path, P: np.ndarray, grey: np.ndarray | None = None, scalar: np.ndarray | None = None,
              scalar_name: str = "distance_m") -> Path:
    """Binary little-endian PLY with optional grey colour and one float property."""
    path = Path(path)
    n = len(P)
    props = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if grey is not None:
        props += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if scalar is not None:
        props += [(scalar_name, "f4")]
    arr = np.zeros(n, dtype=props)
    arr["x"], arr["y"], arr["z"] = P[:, 0], P[:, 1], P[:, 2]
    if grey is not None:
        arr["red"] = arr["green"] = arr["blue"] = grey
    if scalar is not None:
        arr[scalar_name] = scalar
    tmap = {"f4": "float", "u1": "uchar"}
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property {tmap[t]} {k}\n" for k, t in props) + "end_header\n"
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(arr.tobytes())
    return path
