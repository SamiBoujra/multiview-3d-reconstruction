"""Phase 5 experiment CLI end to end on a reduced configuration (subprocess).

Half-resolution cameras, two rings of 6 views, few planes and PatchMatch iterations, and
ground-truth surface samples instead of SfM points.
"""

import json

import pytest

from tests.conftest import REPO_ROOT
from tests.integration.test_cli import run

pytestmark = pytest.mark.integration


def test_phase5_experiments_small(tmp_path):
    base = (REPO_ROOT / "configs" / "phase5.yaml").as_posix()
    cfg = tmp_path / "small.yaml"
    cfg.write_text(f"""_base_: {base}
dataset:
  camera: {{width: 320, height: 240, fx: 400.0, fy: 400.0, cx: 159.5, cy: 119.5}}
  trajectory:
    rings: [[6, 0.5, 0.0], [6, 2.5, 30.0]]
phase4:
  mvs:
    sparse_points: ground_truth_samples
    fronto_planes: 48
    ground_planes: 24
phase5:
  patchmatch: {{iterations: 2, window: 11, stride: 2}}
  depth_maps:
    ref_views: [0]
    trace_iterations: [0, 2]
    methods:
      pm_init_sweep: {{iterations: 2}}
      pm_init_sweep_12: {{iterations: 2}}
  fusion:
    min_consistent: [2]
  texture:
    fine_noise_dn: [0.0, 8.0]
    ref_views: [0]
""", encoding="utf-8")
    out = tmp_path / "out"
    run("experiments/phase5_patchmatch.py", "--quick", "--config", str(cfg), "--out-dir", str(out))
    s = json.loads((out / "summary.json").read_text())["summary"]

    def get(study, variant, metric, group=""):
        return next(r["median"] for r in s if r["study"] == study and r["variant"] == variant
                    and r["metric"] == metric and r["group"] == group)

    # Measured on this setup: within 20 mm 0.18 (sweep) vs 0.49 (PatchMatch from sweep);
    # PatchMatch within 5 mm 0.001 -> 0.10 over two iterations; fused precision at 20 mm
    # 0.975; textureless fraction 0.24 -> 0.014 with 8 grey levels of fine texture.
    sweep = get("depth_maps", "sweep", "within_20mm", "all_refs")
    pm = get("depth_maps", "pm_init_sweep", "within_20mm", "all_refs")
    assert pm > sweep
    assert get("depth_maps", "sweep", "density_textureless", "all_refs") == 0.0  # by construction
    assert get("depth_maps", "pm_trace", "within_5mm", "it=2") > get("depth_maps", "pm_trace", "within_5mm", "it=0")
    assert get("fusion", "pm_init_sweep_ground_truth", "precision_20mm", "min_consistent=2") > 0.8
    assert get("texture", "scene", "textureless_fraction", "noise=8") < get("texture", "scene",
                                                                           "textureless_fraction", "noise=0")
    for name in ("depth_example.png", "depth_methods.png", "convergence.png", "fusion.png", "texture.png"):
        assert (out / "figures" / name).exists()
    assert (out / "examples.npz").exists()
