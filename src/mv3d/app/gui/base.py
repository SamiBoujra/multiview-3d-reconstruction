"""Shared state of the application and the base class of every tab."""

from __future__ import annotations

from functools import cached_property
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from mv3d.app.results import tables as T
from mv3d.app.results.bundle import DemoBundle


class LabContext:
    """What every tab needs: the demo bundle, the mode, and cached derived tables."""

    def __init__(self, bundle: DemoBundle | None, mode: str = "demo"):
        self.bundle = bundle
        self.mode = mode

    @property
    def live(self) -> bool:
        return self.mode == "live"

    @cached_property
    def dense_records(self) -> list[dict]:
        if self.bundle is None:
            return []
        srcs = {}
        for name in ("phase4", "phase5", "phase6_reconstruction", "phase6_5_reconstruction_tiny",
                     "phase6_5_reconstruction_scene4001"):
            try:
                srcs[name] = self.bundle.records(name)
            except Exception:  # noqa: BLE001 - optional record sets
                pass
        return T.dense_records(srcs)

    def summary(self, name: str) -> Any:
        if self.bundle is None:
            return None
        try:
            return self.bundle.summary(name)
        except Exception:  # noqa: BLE001
            return None


class LabTab(QWidget):
    """A sidebar page. Content is built on first activation (fast start-up)."""

    title = "tab"
    subtitle = ""

    def __init__(self, ctx: LabContext, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._built = False
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(18, 14, 18, 12)
        self.outer.setSpacing(8)

    def activate(self) -> None:
        if not self._built:
            self._built = True
            self.build()

    def build(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def missing(self, what: str) -> None:
        lab = QLabel(f"<b>Not available.</b> {what}")
        lab.setWordWrap(True)
        lab.setObjectName("sub")
        self.outer.addWidget(lab)
        self.outer.addStretch(1)

    def prepare_screenshot(self) -> None:
        """Put the tab in a representative state for the README screenshots."""


def kpi(value: str, label: str, tooltip: str = "") -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(12, 8, 12, 8)
    lay.setSpacing(0)
    v = QLabel(value)
    v.setObjectName("kpi_value")
    lab = QLabel(label)
    lab.setObjectName("kpi_label")
    lab.setWordWrap(True)
    lay.addWidget(v)
    lay.addWidget(lab)
    if tooltip:
        f.setToolTip(tooltip)
    return f


def kpi_row(items: list[tuple[str, str, str]]) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(8)
    for v, lab, tip in items:
        lay.addWidget(kpi(v, lab, tip), 1)
    return w


def scroll(widget: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setWidget(widget)
    return s


# ----------------------------------------------------------------------------- light background jobs
class _Signals(QObject):
    done = Signal(object)
    error = Signal(str)


class ThreadJob(QRunnable):
    """A short computation (< ~1 s, e.g. one geometry experiment) on the Qt thread pool.

    Heavy jobs use :class:`mv3d.app.gui.runner.JobRunner` (separate process, cancellable)."""

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()

    def run(self):
        import traceback

        try:
            self.signals.done.emit(self.fn(*self.args, **self.kwargs))
        except Exception:  # noqa: BLE001
            self.signals.error.emit(traceback.format_exc())


def submit(job: ThreadJob) -> None:
    QThreadPool.globalInstance().start(job)
