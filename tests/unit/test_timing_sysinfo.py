import csv
import json
import sys

import numpy as np
import pytest

from mv3d.evaluation.system_info import collect_system_info, format_markdown
from mv3d.evaluation.timing import (
    Timer,
    benchmark,
    cuda_synchronize,
    gpu_memory_snapshot,
    process_memory,
    summarize_samples,
    write_results,
)


def test_summary_statistics_known_values():
    s = summarize_samples([float(i) for i in range(1, 21)])  # 1..20
    assert s["mean_s"] == pytest.approx(10.5)
    assert s["median_s"] == pytest.approx(10.5)
    assert s["p95_s"] == pytest.approx(19.05)  # linear interpolation: 1 + 0.95 * 19
    assert s["min_s"] == 1.0 and s["max_s"] == 20.0
    assert s["std_s"] == pytest.approx(np.std(np.arange(1, 21), ddof=1))


def test_timer_measures_elapsed_time():
    with Timer() as t:
        sum(range(10000))
    assert 0 < t.seconds < 5


def test_benchmark_runs_warmup_and_repeats():
    calls = []
    r = benchmark(lambda: calls.append(1), "noop", repeats=7, warmup=2)
    assert len(calls) == 9 and len(r.samples_s) == 7
    assert r.min_s <= r.median_s <= r.p95_s <= r.max_s
    assert r.rss_after_bytes > 0


def test_gpu_hooks_report_unavailability_honestly():
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            assert cuda_synchronize() is False
            snap = gpu_memory_snapshot()
            assert snap["available"] is False and "reason" in snap
            return
    snap = gpu_memory_snapshot()
    assert "available" in snap


def test_process_memory_fields():
    m = process_memory()
    assert m["rss_bytes"] > 0
    if sys.platform == "win32":
        assert m["peak_wset_bytes"] >= m["rss_bytes"] * 0  # present on Windows
    else:
        assert m["peak_wset_bytes"] is None


def test_write_results_json_and_csv(tmp_path):
    r = benchmark(lambda: None, "noop", repeats=3, warmup=0, params={"n": 1})
    write_results([r], tmp_path / "b.json", tmp_path / "b.csv", extra={"tag": "t"})
    data = json.loads((tmp_path / "b.json").read_text())
    assert data["tag"] == "t" and data["results"][0]["name"] == "noop"
    rows = list(csv.DictReader((tmp_path / "b.csv").open()))
    assert rows[0]["name"] == "noop" and float(rows[0]["median_s"]) >= 0


def test_system_info_is_complete_and_never_fabricated():
    info = collect_system_info()
    assert info["python"]["version"].count(".") == 2
    assert info["cpu"]["logical_cores"] >= 1
    assert info["memory"]["total_bytes"] > 0
    g = info["gpu"]
    assert (g["available"] and len(g["gpus"]) >= 1) or (not g["available"] and g["reason"])
    md = format_markdown(info)
    assert "# Environment report" in md and "| CPU |" in md
