"""Wall-clock timing and memory measurement utilities.

* Time is measured with :func:`time.perf_counter` (monotonic, highest
  available resolution).
* :func:`benchmark` runs ``warmup`` untimed calls, then ``repeats`` timed calls,
  and reports mean / median / p95 / std / min / max.
* GPU work is asynchronous: pass ``sync=cuda_synchronize`` so every timed
  interval ends only after queued kernels finished. Without PyTorch+CUDA the
  sync function is a recorded no-op (the result says so).
* Memory: process RSS (and peak working set on Windows) via psutil; Python
  heap peak via ``tracemalloc`` (optional, adds overhead, off by default); GPU
  memory only through PyTorch's allocator counters when PyTorch+CUDA exist.
  Nothing is estimated or invented: unavailable fields are ``None`` with a
  reason.
"""

from __future__ import annotations

import csv
import gc
import json
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import psutil


# --------------------------------------------------------------------------- #
# CUDA helpers (optional, PyTorch only; never imported unless installed)
# --------------------------------------------------------------------------- #
def _torch_cuda():
    try:
        import torch  # type: ignore
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def cuda_available() -> bool:
    return _torch_cuda() is not None


def cuda_synchronize() -> bool:
    """Block until all queued CUDA work is done. Returns False if not applicable."""
    torch = _torch_cuda()
    if torch is None:
        return False
    torch.cuda.synchronize()
    return True


def gpu_memory_snapshot() -> dict[str, Any]:
    """PyTorch caching-allocator counters for device 0 (bytes), or an explicit 'unavailable'."""
    torch = _torch_cuda()
    if torch is None:
        return {"available": False, "reason": "PyTorch with CUDA is not installed/available"}
    return {
        "available": True,
        "source": "torch.cuda allocator (this process only)",
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def reset_gpu_peak() -> None:
    torch = _torch_cuda()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- #
# CPU memory
# --------------------------------------------------------------------------- #
def process_memory() -> dict[str, Any]:
    """Current process memory (bytes). ``peak_wset_bytes`` exists on Windows only."""
    info = psutil.Process().memory_info()
    out: dict[str, Any] = {"rss_bytes": int(info.rss)}
    peak = getattr(info, "peak_wset", None)
    out["peak_wset_bytes"] = int(peak) if peak is not None else None
    return out


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
class Timer:
    """Context manager: ``with Timer() as t: ...; t.seconds``."""

    def __init__(self, sync: Callable[[], Any] | None = None):
        self.sync = sync
        self.seconds = float("nan")

    def __enter__(self) -> "Timer":
        if self.sync:
            self.sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if self.sync:
            self.sync()
        self.seconds = time.perf_counter() - self._t0


@dataclass
class TimingResult:
    name: str
    repeats: int
    warmup: int
    mean_s: float
    median_s: float
    p95_s: float
    std_s: float
    min_s: float
    max_s: float
    cuda_synchronized: bool
    rss_before_bytes: int
    rss_after_bytes: int
    peak_wset_bytes: int | None
    python_heap_peak_bytes: int | None
    gpu_memory: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    samples_s: list[float] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{self.name}: median {self.median_s * 1e3:.3f} ms, mean {self.mean_s * 1e3:.3f} ms, "
                f"p95 {self.p95_s * 1e3:.3f} ms (n={self.repeats}, warmup={self.warmup})")


def summarize_samples(samples: Iterable[float]) -> dict[str, float]:
    s = np.asarray(list(samples), dtype=np.float64)
    if s.size == 0:
        raise ValueError("no samples")
    return {
        "mean_s": float(s.mean()),
        "median_s": float(np.median(s)),
        # p95 with linear interpolation between order statistics (numpy default).
        "p95_s": float(np.percentile(s, 95)),
        "std_s": float(s.std(ddof=1)) if s.size > 1 else 0.0,
        "min_s": float(s.min()),
        "max_s": float(s.max()),
    }


def benchmark(fn: Callable[[], Any], name: str, repeats: int = 20, warmup: int = 3,
              sync: Callable[[], Any] | None = None, trace_python_heap: bool = False,
              params: dict[str, Any] | None = None) -> TimingResult:
    """Time ``fn()``; GC is collected before the loop and disabled during each call."""
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")
    for _ in range(warmup):
        fn()
    synced = bool(sync and sync())  # probe once: did a real synchronisation happen?
    reset_gpu_peak()
    gc.collect()
    rss_before = process_memory()["rss_bytes"]
    if trace_python_heap:
        tracemalloc.start()
    samples = []
    gc_was_enabled = gc.isenabled()
    try:
        for _ in range(repeats):
            gc.disable()
            with Timer(sync=sync) as t:
                fn()
            if gc_was_enabled:
                gc.enable()
            samples.append(t.seconds)
    finally:
        if gc_was_enabled:
            gc.enable()
        heap_peak = None
        if trace_python_heap:
            heap_peak = int(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
    mem = process_memory()
    return TimingResult(
        name=name, repeats=repeats, warmup=warmup, **summarize_samples(samples),
        cuda_synchronized=synced, rss_before_bytes=rss_before, rss_after_bytes=mem["rss_bytes"],
        peak_wset_bytes=mem["peak_wset_bytes"], python_heap_peak_bytes=heap_peak,
        gpu_memory=gpu_memory_snapshot(), params=dict(params or {}), samples_s=samples,
    )


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
_CSV_FIELDS = ["name", "params", "repeats", "warmup", "mean_s", "median_s", "p95_s", "std_s", "min_s", "max_s",
               "cuda_synchronized", "rss_before_bytes", "rss_after_bytes", "peak_wset_bytes",
               "python_heap_peak_bytes", "gpu_memory_available"]


def write_results(results: list[TimingResult], json_path, csv_path, extra: dict[str, Any] | None = None) -> None:
    jp, cp = Path(json_path), Path(csv_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    payload = {**(extra or {}), "results": [asdict(r) for r in results]}
    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        for r in results:
            row = {k: v for k, v in asdict(r).items() if k in _CSV_FIELDS}
            row["params"] = json.dumps(r.params, sort_keys=True)
            row["gpu_memory_available"] = r.gpu_memory.get("available", False)
            w.writerow(row)
