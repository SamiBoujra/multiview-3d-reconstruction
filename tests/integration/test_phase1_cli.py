"""Phase 1 CLIs run end to end (quick settings) in a subprocess."""

import json

import pytest

from tests.integration.test_cli import run

pytestmark = pytest.mark.integration


def test_phase1_experiments_quick(tmp_path):
    run("experiments/phase1_geometry.py", "--quick", "--only", "noise", "--only", "trajectory",
        "--out-dir", str(tmp_path))
    s = json.loads((tmp_path / "summary.json").read_text())
    tasks = {(r["study"], r["task"]) for r in s["summary"]}
    assert {("noise", "triangulation"), ("noise", "pnp"), ("noise", "relative_pose"),
            ("trajectory", "triangulation")} <= tasks
    zero = [r for r in s["summary"] if r["study"] == "noise" and r["sigma_px"] == 0.0
            and r["task"] == "triangulation"]
    assert zero and all(r["median"] < 1e-9 for r in zero)  # exact without noise
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "figures" / "noise_triangulation.png").exists()


def test_phase1_benchmark_quick(tmp_path):
    run("benchmarks/benchmark_geometry.py", "--repeats", "1", "--warmup", "0", "--out-dir", str(tmp_path))
    data = json.loads((tmp_path / "benchmark_phase1.json").read_text())
    assert any(r["name"] == "pnp" for r in data["results"])
