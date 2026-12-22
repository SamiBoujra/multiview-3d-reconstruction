"""Smoke tests of the desktop application (skipped when PySide6 is not installed, e.g. in the CPU CI).

The window is built offscreen with the 3D viewer disabled (``MV3D_NO_3D``); every tab is activated and
must build without an exception in demo mode. The JobRunner is checked with real worker processes:
result, progress, failure and cancellation.
"""

from __future__ import annotations

import os
import sys
import time
import traceback

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["MV3D_NO_3D"] = "1"

from PySide6.QtWidgets import QApplication  # noqa: E402

from mv3d.app.results.bundle import DemoBundle, locate_bundle  # noqa: E402

BUNDLE = locate_bundle()


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    from mv3d.app.gui import style

    style.apply_matplotlib()
    yield a


def _wait(app, cond, timeout):
    t0 = time.perf_counter()
    while not cond() and time.perf_counter() - t0 < timeout:
        app.processEvents()
        time.sleep(0.02)
    return cond()


@pytest.mark.skipif(BUNDLE is None, reason="no demo bundle (scripts/build_demo_bundle.py)")
def test_every_tab_builds_in_demo_mode(app, monkeypatch):
    from mv3d.app.gui.base import LabContext
    from mv3d.app.gui.main_window import MainWindow
    from mv3d.app.gui.tabs import TAB_CLASSES

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: errors.append("".join(traceback.format_exception(t, v, tb))))
    win = MainWindow(LabContext(DemoBundle(BUNDLE), "demo"))
    win.show()
    assert len(win.tabs) == len(TAB_CLASSES) == 9
    for tab in win.tabs:
        tab.activate()  # builds the page; an exception here fails the test
        app.processEvents()
        assert tab._built, tab.title
    win.goto(win.tabs[4].title)
    app.processEvents()
    assert not errors, errors[0]
    assert "Mode: demo" in win.statusBar().currentMessage()
    win.close()


def test_job_runner_result_failure_and_cancel(app):
    from mv3d.app.gui.runner import JobRunner

    r = JobRunner()
    ev = {"progress": []}
    r.progress.connect(lambda f, m: ev["progress"].append(m))
    r.finished.connect(lambda res, wall: ev.setdefault("result", res))
    r.failed.connect(lambda msg: ev.setdefault("error", msg))
    r.cancelled.connect(lambda: ev.setdefault("cancelled", True))

    r.start("tests.unit._app_jobs:quick", {"x": 21})
    assert _wait(app, lambda: "result" in ev, 60)
    assert ev["result"] == {"echo": 42} and "half" in ev["progress"] and not r.running

    r.start("tests.unit._app_jobs:broken", {})
    assert _wait(app, lambda: "error" in ev, 60)
    assert "deliberate failure" in ev["error"]

    r.start("tests.unit._app_jobs:slow", {})
    assert _wait(app, lambda: "sleeping" in ev["progress"], 60)
    proc = r._proc
    r.cancel()
    assert ev.get("cancelled") and not r.running and not proc.is_alive()
