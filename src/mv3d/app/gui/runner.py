"""Run a live job in a separate *process*, never in the GUI thread.

A process (not a thread) is used because the scientific code is CPU-bound NumPy/OpenCV/PyTorch that
cannot be interrupted cooperatively: cancelling terminates the worker process, which is always safe
(it writes nothing). Progress and the result come back through a ``multiprocessing`` queue polled by
a ``QTimer`` in the GUI thread, so the interface stays responsive.

A job is a top-level function ``f(params: dict, progress: callable) -> picklable`` named as
``"package.module:function"``.
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import queue
import time
import traceback
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal


def _worker(target: str, params: dict, q) -> None:  # runs in the child process
    try:
        mod, fn = target.split(":")
        f = getattr(importlib.import_module(mod), fn)

        def progress(frac: float, msg: str = "") -> None:
            q.put(("progress", float(frac), str(msg)))

        q.put(("result", f(params, progress)))
    except BaseException:  # noqa: BLE001 - everything is reported to the GUI
        q.put(("error", traceback.format_exc()))


class JobRunner(QObject):
    progress = Signal(float, str)
    finished = Signal(object, float)  # result, wall seconds
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, parent=None, poll_ms: int = 100):
        super().__init__(parent)
        self._ctx = mp.get_context("spawn")
        self._proc = None
        self._q = None
        self._t0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(poll_ms)
        self._timer.timeout.connect(self._poll)

    @property
    def running(self) -> bool:
        return self._proc is not None

    def start(self, target: str, params: dict[str, Any]) -> None:
        if self.running:
            raise RuntimeError("a job is already running")
        self._q = self._ctx.Queue()
        self._proc = self._ctx.Process(target=_worker, args=(target, params, self._q), daemon=True)
        self._t0 = time.perf_counter()
        self._proc.start()
        self._timer.start()
        self.progress.emit(0.0, "starting worker process")

    def cancel(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.join(2)
            self._cleanup()
            self.cancelled.emit()

    def _cleanup(self) -> None:
        self._timer.stop()
        self._proc = None
        self._q = None

    def _poll(self) -> None:
        if self._q is None:
            return
        try:
            while True:
                kind, *payload = self._q.get_nowait()
                if kind == "progress":
                    self.progress.emit(payload[0], payload[1])
                elif kind == "result":
                    dt = time.perf_counter() - self._t0
                    self._proc.join(5)
                    self._cleanup()
                    self.finished.emit(payload[0], dt)
                    return
                elif kind == "error":
                    self._proc.join(5)
                    self._cleanup()
                    self.failed.emit(payload[0])
                    return
        except queue.Empty:
            pass
        if self._proc is not None and not self._proc.is_alive() and self._q.empty():
            code = self._proc.exitcode
            self._cleanup()
            self.failed.emit(f"worker process exited with code {code} without a result")
