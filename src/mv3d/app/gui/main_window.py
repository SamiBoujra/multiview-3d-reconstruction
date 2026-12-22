"""Main window: navigation sidebar, stacked pages, mode indicator and environment status."""

from __future__ import annotations

import platform

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QStackedWidget,
                               QVBoxLayout, QWidget)

from mv3d.app.live.common import torch_status

from .base import LabContext
from .tabs import TAB_CLASSES


class MainWindow(QMainWindow):
    def __init__(self, ctx: LabContext):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("Multi-View 3D Reconstruction Lab")
        self.resize(1500, 920)
        central = QWidget()
        self.setCentralWidget(central)
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        brand = QLabel("Multi-View 3D\nReconstruction Lab")
        brand.setObjectName("brand")
        sub = QLabel("geometry · SfM · stereo · MVS · learning")
        sub.setObjectName("brand_sub")
        sl.addWidget(brand)
        sl.addWidget(sub)
        self.nav = QListWidget()
        self.nav.setObjectName("sidebar")
        sl.addWidget(self.nav, 1)
        mode = QLabel("DEMO MODE · cached results" if ctx.mode == "demo" else "LIVE MODE · runs algorithms")
        mode.setObjectName("mode_demo" if ctx.mode == "demo" else "mode_live")
        mode.setAlignment(Qt.AlignCenter)
        mw = QWidget()
        mw.setObjectName("sidebar")
        ml = QVBoxLayout(mw)
        ml.setContentsMargins(12, 8, 12, 12)
        ml.addWidget(mode)
        sl.addWidget(mw)
        lay.addWidget(side)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.tabs = []
        for cls in TAB_CLASSES:
            t = cls(ctx)
            self.tabs.append(t)
            self.stack.addWidget(t)
            QListWidgetItem(cls.title, self.nav)
        self.nav.currentRowChanged.connect(self.show_tab)
        self.nav.setCurrentRow(0)
        ts = torch_status()
        b = ctx.bundle
        bits = [f"Mode: {ctx.mode}",
                f"Bundle: {b.manifest.get('profile', '?')} @ {b.git_commit[:7]}" if b else "Bundle: none",
                f"PyTorch {ts['version']} · CUDA {'yes: ' + ts['device_name'] if ts['cuda'] else 'no'}"
                if ts["installed"] else "PyTorch: not installed (learned live methods disabled)",
                f"{platform.system()} · Python {platform.python_version()}"]
        self.statusBar().showMessage("   |   ".join(bits))

    def show_tab(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        self.tabs[i].activate()

    def goto(self, title: str) -> None:
        for i, t in enumerate(self.tabs):
            if t.title == title:
                self.nav.setCurrentRow(i)
                return

    def closeEvent(self, ev):  # noqa: N802 - Qt API
        for t in self.tabs:
            for v in t.findChildren(QWidget):
                if hasattr(v, "runner") and getattr(v.runner, "running", False):
                    v.runner.cancel()
            close = getattr(t, "shutdown", None)
            if close:
                close()
        super().closeEvent(ev)
