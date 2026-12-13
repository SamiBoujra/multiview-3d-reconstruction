"""End-to-end CLI tests: each script runs in a fresh subprocess from the repo root."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from mv3d.datasets.io import load_dataset
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration


def run(*args, env_extra=None):
    env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg", **(env_extra or {})}
    r = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, f"{args} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    return r.stdout


def test_generate_and_visualize(tmp_path):
    ds_dir = tmp_path / "ds"
    run("scripts/generate_synthetic_dataset.py", "--out-dir", str(ds_dir),
        "--set", "dataset.noise.sigma_px=0.5", "--set", "dataset.outliers.fraction=0.05")
    ds = load_dataset(ds_dir)
    assert ds.num_cameras == 8 and ds.num_points == 500 and ds.observations.is_outlier.any()
    assert len(list((ds_dir / "images").glob("cam_*_points.png"))) == 8
    with pytest.raises(AssertionError):  # refuses to overwrite
        run("scripts/generate_synthetic_dataset.py", "--out-dir", str(ds_dir))

    fig_dir = tmp_path / "figs"
    run("scripts/visualize_dataset.py", "--dataset", str(ds_dir), "--out-dir", str(fig_dir))
    for name in ("scene_3d.png", "trajectory_topdown.png", "observations_grid.png",
                 "visibility_histogram.png", "noise_histogram.png", "point_cloud_viewer.html"):
        assert (fig_dir / name).stat().st_size > 1000, name


def test_cli_generation_is_reproducible(tmp_path):
    for name in ("a", "b"):
        run("scripts/generate_synthetic_dataset.py", "--out-dir", str(tmp_path / name), "--no-images")
    ma = json.loads((tmp_path / "a" / "metadata.json").read_text())
    mb = json.loads((tmp_path / "b" / "metadata.json").read_text())
    assert ma["array_sha256"] == mb["array_sha256"]
    assert ma["config_sha256"] == mb["config_sha256"]


def test_inspect_environment(tmp_path):
    run("scripts/inspect_environment.py", "--out-dir", str(tmp_path))
    info = json.loads((tmp_path / "environment.json").read_text())
    assert "gpu" in info and "cpu" in info and (tmp_path / "environment.md").exists()


def test_benchmark_quick(tmp_path):
    run("benchmarks/benchmark_environment.py", "--repeats", "2", "--warmup", "0", "--out-dir", str(tmp_path))
    data = json.loads((tmp_path / "benchmark_phase0.json").read_text())
    names = {r["name"] for r in data["results"]}
    assert {"numpy_matmul_f64", "generate_synthetic_dataset", "reference_projection", "save_load_roundtrip"} <= names
    assert all(r["median_s"] > 0 for r in data["results"])
    assert (tmp_path / "benchmark_phase0.csv").exists()


def test_cpu_only_execution(tmp_path):
    """Generation must work with every GPU hidden and must not import torch."""
    code = (
        "import sys; from mv3d.core.config import load_config;"
        "from mv3d.datasets.synthetic import generate_synthetic_dataset;"
        "ds = generate_synthetic_dataset(load_config('configs/synthetic.yaml'));"
        "import mv3d.evaluation.timing, mv3d.visualization.cameras;"
        "assert 'torch' not in sys.modules, 'torch was imported';"
        "print(len(ds.observations))"
    )
    out = run("-c", code, env_extra={"CUDA_VISIBLE_DEVICES": ""})
    assert int(out.strip()) > 0
