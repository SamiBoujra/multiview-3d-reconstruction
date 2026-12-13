import json

import numpy as np
import pytest
import yaml

from mv3d.datasets.io import load_dataset, save_dataset
from mv3d.datasets.synthetic import generate_synthetic_dataset


@pytest.fixture
def noisy_ds(make_cfg):
    cfg = make_cfg("dataset.noise.sigma_px=0.7", "dataset.outliers.fraction=0.05", "dataset.dropout.probability=0.1")
    return cfg, generate_synthetic_dataset(cfg)


def test_roundtrip_is_bit_exact(tmp_path, noisy_ds):
    cfg, ds = noisy_ds
    out = save_dataset(ds, tmp_path / "ds", config=cfg)
    for f in ("metadata.json", "cameras.json", "points3d.npy", "observations.npz", "config.yaml"):
        assert (out / f).is_file()
    back = load_dataset(out)
    np.testing.assert_array_equal(back.points3d, ds.points3d)
    np.testing.assert_array_equal(back.point_ids, ds.point_ids)
    np.testing.assert_array_equal(back.visibility, ds.visibility)
    np.testing.assert_array_equal(back.geometric_visibility, ds.geometric_visibility)
    for k in ("camera_ids", "point_ids", "uv_gt", "uv", "is_outlier", "depth"):
        np.testing.assert_array_equal(getattr(back.observations, k), getattr(ds.observations, k))
    for a, b in zip(back.cameras, ds.cameras):
        assert (a.camera_id, a.width, a.height) == (b.camera_id, b.width, b.height)
        np.testing.assert_array_equal(a.K, b.K)
        np.testing.assert_array_equal(a.R_cw, b.R_cw)
        np.testing.assert_array_equal(a.t_cw, b.t_cw)
    assert yaml.safe_load((out / "config.yaml").read_text())["dataset"]["noise"]["sigma_px"] == 0.7


def test_files_document_conventions_ids_and_seed(tmp_path, noisy_ds):
    cfg, ds = noisy_ds
    out = save_dataset(ds, tmp_path / "ds", config=cfg)
    meta = json.loads((out / "metadata.json").read_text())
    cams = json.loads((out / "cameras.json").read_text())
    assert meta["seed"] == 42 and meta["schema_version"].startswith("1.")
    assert "X right, Y down, Z forward" in cams["conventions"]["camera_frame"]
    c0 = cams["cameras"][0]
    assert {"camera_id", "width", "height", "fx", "fy", "cx", "cy", "K", "R_cw", "t_cw", "C_w"} <= set(c0)
    with np.load(out / "observations.npz") as z:
        assert {"point3d_ids", "camera_ids", "point_ids", "uv_gt", "uv", "is_outlier", "visibility",
                "geometric_visibility", "depth"} <= set(z.files)


def test_refuses_to_overwrite_without_flag(tmp_path, noisy_ds):
    cfg, ds = noisy_ds
    save_dataset(ds, tmp_path / "ds", config=cfg)
    with pytest.raises(FileExistsError):
        save_dataset(ds, tmp_path / "ds", config=cfg)
    save_dataset(ds, tmp_path / "ds", config=cfg, overwrite=True)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "precious.txt").write_text("x")
    with pytest.raises(FileExistsError):  # not a dataset dir: never deleted
        save_dataset(ds, tmp_path / "other", config=cfg, overwrite=True)
    assert (tmp_path / "other" / "precious.txt").exists()


def test_checksum_detects_tampering(tmp_path, noisy_ds):
    cfg, ds = noisy_ds
    out = save_dataset(ds, tmp_path / "ds", config=cfg)
    pts = np.load(out / "points3d.npy")
    pts[0, 0] += 1e-6
    np.save(out / "points3d.npy", pts)
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(out)
    load_dataset(out, verify_checksums=False)
