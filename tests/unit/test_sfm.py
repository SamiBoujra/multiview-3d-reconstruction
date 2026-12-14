"""Incremental SfM end to end on small synthetic scenes."""

import numpy as np
import pytest

from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.rng import stream_rng
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.datasets.tracks import dense_tracks
from mv3d.evaluation.reconstruction import evaluate_reconstruction
from mv3d.sfm.incremental import merge_options, run_incremental_sfm


def _run(make_cfg, *ov, options=None, seed=7):
    ds = generate_synthetic_dataset(make_cfg("dataset.scene.num_points=200", *ov))
    tr = dense_tracks(ds)
    K = [PinholeCamera.from_dataset_camera(k).intrinsics for k in ds.cameras]
    rec = run_incremental_sfm(K, tr.uv, tr.mask, stream_rng(seed, "sfm"), options)
    m = evaluate_reconstruction(rec.R_cw, rec.t_cw, rec.registered, rec.points, rec.obs,
                                [c.R_cw for c in ds.cameras], np.stack([c.center_w for c in ds.cameras]),
                                ds.points3d, tr.mask, tr.is_outlier, tr.uv, K)
    return rec, m


def test_noise_free_reconstruction_is_exact(make_cfg):
    rec, m = _run(make_cfg)
    assert m["registered_fraction"] == 1.0 and m["completeness"] == 1.0
    assert m["point_rmse_m"] < 1e-9 and m["rotation_err_deg_max"] < 1e-8 and m["center_err_m_max"] < 1e-9


def test_outliers_rejected_and_accuracy_kept(make_cfg):
    rec, m = _run(make_cfg, "dataset.noise.sigma_px=0.5", "dataset.outliers.fraction=0.2")
    assert m["registered_fraction"] == 1.0
    assert m["outlier_contamination"] < 0.002
    assert m["point_err_m_median"] < 0.004 and m["rotation_err_deg_max"] < 0.1


def test_deterministic(make_cfg):
    a, _ = _run(make_cfg, "dataset.noise.sigma_px=0.5", "dataset.outliers.fraction=0.1")
    b, _ = _run(make_cfg, "dataset.noise.sigma_px=0.5", "dataset.outliers.fraction=0.1")
    assert np.array_equal(a.R_cw, b.R_cw) and np.array_equal(a.points, b.points, equal_nan=True)


@pytest.mark.parametrize("mode", ["none", "final"])
def test_ba_modes_run(make_cfg, mode):
    rec, m = _run(make_cfg, "dataset.noise.sigma_px=0.5", options={"ba": {"mode": mode}})
    assert m["registered_fraction"] == 1.0
    assert (rec.ba_runs == 0) == (mode == "none")


def test_option_validation():
    with pytest.raises(KeyError):
        merge_options({"ba": {"nonsense": 1}})
    with pytest.raises(ValueError):
        merge_options({"ba": {"mode": "sometimes"}})


def test_min_views_three_applies_to_final_points(make_cfg):
    rec, m = _run(make_cfg, "dataset.noise.sigma_px=0.5", options={"triangulation": {"min_views": 3}})
    assert m["registered_fraction"] == 1.0 and m["completeness"] > 0.9
    assert rec.obs[rec.valid_points].sum(1).min() >= 3
