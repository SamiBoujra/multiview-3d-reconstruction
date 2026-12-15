"""Phase 3 experiment CLI end to end on a reduced configuration (subprocess)."""

import json

import pytest

from tests.conftest import REPO_ROOT
from tests.integration.test_cli import run

pytestmark = pytest.mark.integration


def test_phase3_experiments_small(tmp_path):
    base = (REPO_ROOT / "configs" / "phase3.yaml").as_posix()
    cfg = tmp_path / "small.yaml"
    cfg.write_text(f"""_base_: {base}
dataset:
  trajectory:
    rings: [[12, 1.5, 0.0], [12, 2.5, 15.0]]
phase3:
  matching_study: {{separations: [1], cross_ring: false, ratios: [0.8]}}
  end_to_end: {{variants: {{sift: {{}}}}}}
""", encoding="utf-8")
    run("experiments/phase3_images.py", "--quick", "--config", str(cfg), "--out-dir", str(tmp_path / "out"))
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    reg = [r for r in s["summary"] if r["variant"] == "sift" and r["metric"] == "registered_fraction"]
    assert reg and reg[0]["median"] == 1.0
    assert (tmp_path / "out" / "figures" / "reconstruction_example.png").exists()
    assert (tmp_path / "out" / "example_sift.npz").exists()
