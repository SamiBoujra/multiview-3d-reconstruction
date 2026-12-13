"""Synthetic generator: determinism, shapes, IDs, visibility, noise, dropout, outliers."""

import cv2
import numpy as np
import pytest

from mv3d.datasets.io import array_checksums
from mv3d.datasets.schema import validate_dataset
from mv3d.datasets.synthetic import generate_synthetic_dataset
from tests.conftest import PIXEL_ATOL


@pytest.fixture(scope="module")
def ds_default(base_cfg):
    return generate_synthetic_dataset(base_cfg)


# ----------------------------------------------------------------- determinism
def test_same_seed_gives_bit_identical_dataset(base_cfg):
    a = generate_synthetic_dataset(base_cfg)
    b = generate_synthetic_dataset(base_cfg)
    assert array_checksums(a) == array_checksums(b)
    np.testing.assert_array_equal(a.points3d, b.points3d)
    np.testing.assert_array_equal(a.observations.uv, b.observations.uv)


def test_different_seed_changes_points(make_cfg, ds_default):
    other = generate_synthetic_dataset(make_cfg("seed=7"))
    assert not np.allclose(other.points3d, ds_default.points3d)


def test_noise_settings_do_not_change_points_or_cameras(make_cfg, ds_default):
    noisy = generate_synthetic_dataset(make_cfg("dataset.noise.sigma_px=1.0", "dataset.outliers.fraction=0.1",
                                                "dataset.dropout.probability=0.2"))
    np.testing.assert_array_equal(noisy.points3d, ds_default.points3d)
    for a, b in zip(noisy.cameras, ds_default.cameras):
        np.testing.assert_array_equal(a.R_cw, b.R_cw)
        np.testing.assert_array_equal(a.t_cw, b.t_cw)
    np.testing.assert_array_equal(noisy.geometric_visibility, ds_default.geometric_visibility)


# ------------------------------------------------------------ shapes and ids
def test_shapes_and_dtypes(ds_default):
    C, N = 8, 500
    o = ds_default.observations
    M = len(o)
    assert ds_default.points3d.shape == (N, 3) and ds_default.points3d.dtype == np.float64
    assert ds_default.point_ids.shape == (N,)
    assert ds_default.visibility.shape == (C, N) and ds_default.visibility.dtype == bool
    assert o.uv.shape == o.uv_gt.shape == (M, 2)
    assert o.camera_ids.shape == o.point_ids.shape == o.depth.shape == o.is_outlier.shape == (M,)
    assert M == ds_default.visibility.sum() > 0


def test_ids_are_valid_and_unique(ds_default):
    assert [c.camera_id for c in ds_default.cameras] == list(range(8))
    np.testing.assert_array_equal(ds_default.point_ids, np.arange(500))
    o = ds_default.observations
    assert set(np.unique(o.camera_ids)) <= set(range(8))
    assert set(np.unique(o.point_ids)) <= set(range(500))
    pairs = o.camera_ids.astype(np.int64) * 10_000 + o.point_ids
    assert len(np.unique(pairs)) == len(pairs)  # each (camera, point) at most once


# ------------------------------------------- correspondence & exact projection
def test_noise_free_observations_match_opencv_projection(ds_default):
    """Independent check: cv2.projectPoints on points3d[point_ids] (rvec via Rodrigues)."""
    o = ds_default.observations
    assert np.array_equal(o.uv, o.uv_gt)  # sigma = 0, no outliers
    pidx = ds_default.point_index()
    for cam in ds_default.cameras:
        m = o.camera_ids == cam.camera_id
        X = ds_default.points3d[[pidx[int(p)] for p in o.point_ids[m]]]
        rvec, _ = cv2.Rodrigues(cam.R_cw)
        uv_cv, _ = cv2.projectPoints(X, rvec, cam.t_cw, cam.K, None)
        np.testing.assert_allclose(o.uv[m], uv_cv[:, 0, :], rtol=0, atol=PIXEL_ATOL)


def test_noise_free_observations_match_homogeneous_projection_matrix(ds_default):
    """Second independent check: x ~ P X with P = K [R | t] in homogeneous coordinates."""
    o = ds_default.observations
    for cam in ds_default.cameras:
        P = cam.K @ np.hstack([cam.R_cw, cam.t_cw[:, None]])
        m = o.camera_ids == cam.camera_id
        Xh = np.hstack([ds_default.points3d[o.point_ids[m]], np.ones((m.sum(), 1))])
        x = Xh @ P.T
        np.testing.assert_allclose(o.uv_gt[m], x[:, :2] / x[:, 2:], rtol=0, atol=PIXEL_ATOL)
        np.testing.assert_allclose(o.depth[m], x[:, 2], rtol=0, atol=1e-12)  # K row 3 = (0,0,1)


# ------------------------------------------------------- visibility semantics
def test_observations_are_in_bounds_with_positive_depth(ds_default):
    o = ds_default.observations
    assert np.all(o.depth > 0)
    assert np.all((o.uv_gt[:, 0] >= 0) & (o.uv_gt[:, 0] <= 639))
    assert np.all((o.uv_gt[:, 1] >= 0) & (o.uv_gt[:, 1] <= 479))


def test_invisible_pairs_are_really_invisible(make_cfg):
    """With a scene larger than the orbit, some points are behind cameras or outside images.

    Every excluded (camera, point) pair must fail the depth or bounds test under
    an independent homogeneous projection, and every kept one must pass it.
    """
    ds = generate_synthetic_dataset(make_cfg("dataset.scene.half_extent_m=[6.0, 6.0, 2.0]"))
    for i, cam in enumerate(ds.cameras):
        Xc = ds.points3d @ cam.R_cw.T + cam.t_cw
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = cam.fx * Xc[:, 0] / z + cam.cx
            v = cam.fy * Xc[:, 1] / z + cam.cy
        ok = (z > 0) & (u >= 0) & (u <= cam.width - 1) & (v >= 0) & (v <= cam.height - 1)
        np.testing.assert_array_equal(ds.geometric_visibility[i], ok)
    assert (~ds.geometric_visibility).sum() > 0
    behind = sum(((ds.points3d @ c.R_cw.T + c.t_cw)[:, 2] <= 0).sum() for c in ds.cameras)
    assert behind > 0  # the test exercises the depth criterion, not only the bounds


@pytest.mark.parametrize("scene", ["volume_box", "volume_ball", "plane"])
def test_scene_types_are_valid(make_cfg, scene):
    ds = generate_synthetic_dataset(make_cfg(f"dataset.scene.type={scene}"))
    validate_dataset(ds)
    P = ds.points3d
    if scene == "volume_box":
        assert np.all(np.abs(P) <= 1.0)
    elif scene == "volume_ball":
        assert np.all(np.linalg.norm(P, axis=1) <= 1.0 + 1e-12)
    else:
        np.testing.assert_allclose(P[:, 2], 0.0, atol=1e-12)  # plane z = 0 (normal +Z)
        assert np.all(np.abs(P[:, :2]) <= 1.5 + 1e-12)


# --------------------------------------------------- noise, dropout, outliers
def test_gaussian_noise_statistics(make_cfg):
    sigma = 0.5
    ds = generate_synthetic_dataset(make_cfg(f"dataset.noise.sigma_px={sigma}"))
    r = (ds.observations.uv - ds.observations.uv_gt).ravel()
    n = r.size
    # Sample std of n Gaussian draws has standard error ~ sigma / sqrt(2n); allow 5 SE.
    assert abs(r.std() - sigma) < 5 * sigma / np.sqrt(2 * n)
    assert abs(r.mean()) < 5 * sigma / np.sqrt(n)
    np.testing.assert_array_equal(ds.observations.uv_gt, generate_synthetic_dataset(make_cfg()).observations.uv_gt)


def test_dropout_removes_only_visible_observations(make_cfg):
    p = 0.3
    ds = generate_synthetic_dataset(make_cfg(f"dataset.dropout.probability={p}"))
    geo = ds.geometric_visibility
    assert np.all(ds.visibility <= geo)
    rate = 1 - ds.visibility.sum() / geo.sum()
    n = geo.sum()
    assert abs(rate - p) < 5 * np.sqrt(p * (1 - p) / n)  # binomial, 5 SE
    validate_dataset(ds)


def test_outliers_count_bounds_and_minimum_error(make_cfg):
    frac, min_err = 0.1, 20.0
    ds = generate_synthetic_dataset(make_cfg(f"dataset.outliers.fraction={frac}",
                                             f"dataset.outliers.min_error_px={min_err}"))
    o = ds.observations
    assert o.is_outlier.sum() == round(frac * len(o))
    err = np.linalg.norm(o.uv[o.is_outlier] - o.uv_gt[o.is_outlier], axis=1)
    assert np.all(err >= min_err)
    assert np.all((o.uv[o.is_outlier] >= 0).all(axis=1))
    assert np.all(o.uv[o.is_outlier, 0] <= 639) and np.all(o.uv[o.is_outlier, 1] <= 479)
    np.testing.assert_array_equal(o.uv[~o.is_outlier], o.uv_gt[~o.is_outlier])  # sigma = 0


@pytest.mark.parametrize("override", ["dataset.noise.sigma_px=-1", "dataset.dropout.probability=1.0",
                                      "dataset.outliers.fraction=-0.1", "dataset.scene.type=torus",
                                      "dataset.visibility.min_depth_m=-1"])
def test_invalid_settings_raise(make_cfg, override):
    with pytest.raises(ValueError):
        generate_synthetic_dataset(make_cfg(override))


def test_validation_detects_corruption(base_cfg):
    ds = generate_synthetic_dataset(base_cfg)
    ds.observations.point_ids[0] = 9999
    with pytest.raises(ValueError, match="unknown point_id"):
        validate_dataset(ds)
    ds = generate_synthetic_dataset(base_cfg)
    ds.visibility[0, ds.observations.point_ids[0]] = False
    with pytest.raises(ValueError, match="visibility"):
        validate_dataset(ds)


def test_metadata_records_seed_units_and_conventions(ds_default):
    m = ds_default.metadata
    assert m["seed"] == 42
    assert m["units"]["world"] == "metre" and m["units"]["intrinsics"] == "pixel"
    assert "world-to-camera" in m["conventions"]["extrinsics"]
    assert m["statistics"]["num_observations"] == len(ds_default.observations)
