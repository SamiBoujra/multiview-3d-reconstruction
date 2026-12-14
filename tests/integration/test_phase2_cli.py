"""Phase 2 experiment CLI runs end to end (quick settings) in a subprocess."""

import json

import pytest

from tests.integration.test_cli import run

pytestmark = pytest.mark.integration


def test_phase2_experiments_quick(tmp_path):
    run("experiments/phase2_sfm.py", "--quick", "--only", "ba", "--out-dir", str(tmp_path))
    s = json.loads((tmp_path / "summary.json").read_text())
    diff = [r for r in s["summary"] if r["metric"] == "rel_cost_diff_vs_ours"]
    assert diff and all(abs(r["max"]) < 1e-8 for r in diff)
    assert (tmp_path / "results.csv").exists()
