"""Phase 4 experiment CLI end to end on a reduced configuration (subprocess).

Half-resolution cameras, two rings of 8 views, few planes, and ground-truth surface
samples instead of SfM points, so the test runs in about a minute.
"""

import json

import pytest

from tests.conftest import REPO_ROOT
from tests.integration.test_cli import run

pytestmark = pytest.mark.integration


def test_phase4_experiments_small(tmp_path):
    base = (REPO_ROOT / "configs" / "phase4.yaml").as_posix()
    cfg = tmp_path / "small.yaml"
    cfg.write_text(f"""_base_: {base}
dataset:
  camera: {{width: 320, height: 240, fx: 400.0, fy: 400.0, cx: 159.5, cy: 119.5}}
  trajectory:
    rings: [[8, 0.5, 0.0], [8, 2.5, 22.5]]
phase4:
  rectification: {{pairs: [[0, 1]]}}
  two_view:
    rig_views: [0]
    baselines_m: [0.2]
    methods:
      bm_zncc: {{cost: zncc, window: 9, sgm: false}}
      opencv_sgbm: {{block: 5}}
  mvs:
    sparse_points: ground_truth_samples
    fronto_planes: 48
    ground_planes: 24
    depth_maps:
      ref_views: [0]
      variants:
        fronto_best2of4: {{families: [fronto], aggregation: best_k, k: 2, sources: 4}}
        fronto_ground_best2of4: {{families: [fronto, ground], aggregation: best_k, k: 2, sources: 4}}
    fusion:
      variant: fronto_ground_best2of4
      min_consistent: [2]
""", encoding="utf-8")
    out = tmp_path / "out"
    run("experiments/phase4_dense.py", "--quick", "--config", str(cfg), "--out-dir", str(out))
    s = json.loads((out / "summary.json").read_text())["summary"]

    def get(study, variant, metric, group=""):
        return next(r["median"] for r in s if r["study"] == study and r["variant"] == variant
                    and r["metric"] == metric and r["group"] == group)

    assert get("rectification", "0-1", "max_row_error_px") < 1e-9
    assert get("two_view", "opencv_sgbm", "density", "B=0.2") > 0.5
    # Measured on this reduced setup (16 views, 45 deg ring spacing, f = 400 px, 48 planes):
    # precision 0.919 at 20 mm, median accuracy 7.1 mm. The bounds only catch breakage.
    assert get("mvs", "fused_ground_truth", "precision_20mm", "min_consistent=2") > 0.8
    assert get("mvs", "fused_ground_truth", "accuracy_median_m", "min_consistent=2") < 0.015
    for name in ("two_view_example.png", "mvs_depth_example.png", "fusion.png"):
        assert (out / "figures" / name).exists()
    assert (out / "examples.npz").exists()
