"""Robust triangulation: outlier observations, low angles, behind-camera points."""

import numpy as np

from mv3d.camera.pinhole import PinholeCamera
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.datasets.tracks import dense_tracks
from mv3d.geometry.triangulation import triangulate_robust


def _data(make_cfg, *ov):
    ds = generate_synthetic_dataset(make_cfg("dataset.scene.num_points=200", *ov))
    return ds, [PinholeCamera.from_dataset_camera(k) for k in ds.cameras], dense_tracks(ds)


def test_rejects_generated_outliers(make_cfg):
    ds, cams, tr = _data(make_cfg, "dataset.noise.sigma_px=0.5", "dataset.outliers.fraction=0.25")
    res = triangulate_robust(cams, tr.uv, tr.mask, threshold_px=2.0)
    v = res.valid
    assert v.mean() > 0.97
    assert not (res.inliers & tr.is_outlier).any()
    true_inl = tr.mask & ~tr.is_outlier
    assert (res.inliers & true_inl).sum() / true_inl[v].sum() > 0.99
    err = np.linalg.norm(res.X[v] - ds.points3d[v], axis=1)
    assert np.median(err) < 0.005


def test_exact_without_noise_and_min_views(make_cfg):
    ds, cams, tr = _data(make_cfg)
    res = triangulate_robust(cams, tr.uv, tr.mask, threshold_px=1.0)
    assert res.valid.all() and np.abs(res.X - ds.points3d).max() < 1e-9
    many = triangulate_robust(cams, tr.uv, tr.mask, threshold_px=1.0, min_views=tr.mask.sum(1).max() + 1)
    assert not many.valid.any()


def test_low_angle_rejected(make_cfg):
    ds, cams, tr = _data(make_cfg)
    res = triangulate_robust(cams, tr.uv, tr.mask, threshold_px=1.0, min_angle_deg=179.0)
    assert not res.valid.any() and np.isnan(res.X).all()
