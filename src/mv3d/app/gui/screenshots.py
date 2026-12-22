"""Capture every page of the running application (real widgets, real data) for the README.

Qt widgets are rendered with ``QWidget.grab``; each visible VTK view is rendered by VTK itself
(``plotter.screenshot``) and painted into its place, because OpenGL surfaces are not captured by
``grab`` and screen grabs depend on the display (scaling, other windows)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEventLoop, QPoint, QRect, QTimer
from PySide6.QtGui import QImage, QPainter


def _wait(app, ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    app.processEvents()


def grab_window(win, tab):
    from .widgets import Viewer3D

    pix = win.grab()
    painter = QPainter(pix)
    for v in tab.findChildren(Viewer3D):
        if not (v.ok and v.isVisible() and v.width() > 10):
            continue
        img = np.ascontiguousarray(v.plotter.screenshot(return_img=True))
        h, w = img.shape[:2]
        q = QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pos = v.mapTo(win, QPoint(0, 0))
        painter.drawImage(QRect(pos, v.size()), q)
    painter.end()
    return pix


def capture_all(app, win, out: Path, settle_ms: int = 2500) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, tab in enumerate(win.tabs):
        win.nav.setCurrentRow(i)
        _wait(app, 300)
        tab.prepare_screenshot()
        _wait(app, settle_ms)
        pix = grab_window(win, tab)
        name = tab.title.split("  ", 1)[1].lower().replace(" & ", "_").replace(" ", "_")
        p = out / f"app_{i + 1:02d}_{name}.png"
        pix.save(str(p))
        paths.append(p)
        print(f"  {p.name} ({pix.width()}x{pix.height()})", flush=True)
    win.close()
    _wait(app, 200)
    return paths
