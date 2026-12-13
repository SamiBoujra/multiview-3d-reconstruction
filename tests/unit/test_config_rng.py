import numpy as np
import pytest

from mv3d.core.config import apply_override, config_hash, deep_merge, load_config
from mv3d.core.rng import stream_rng
from tests.conftest import REPO_ROOT


def test_inheritance_chain_resolves():
    cfg = load_config(REPO_ROOT / "configs" / "benchmark.yaml")
    assert cfg["seed"] == 42  # from base.yaml
    assert cfg["dataset"]["camera"]["width"] == 640  # from synthetic.yaml
    assert cfg["benchmark"]["repeats"] >= 1
    assert "_base_" not in cfg


def test_default_config_matches_phase0_specification(base_cfg):
    d = base_cfg["dataset"]
    assert base_cfg["seed"] == 42
    assert (d["camera"]["width"], d["camera"]["height"]) == (640, 480)
    assert (d["camera"]["fx"], d["camera"]["fy"], d["camera"]["cx"], d["camera"]["cy"]) == (800, 800, 320, 240)
    assert d["trajectory"]["num_cameras"] == 8 and d["trajectory"]["radius_m"] == 4.0
    assert d["scene"]["num_points"] == 500
    assert d["noise"]["sigma_px"] == 0.0


def test_override_is_typed_and_rejects_unknown_keys(make_cfg):
    cfg = make_cfg("dataset.noise.sigma_px=0.25", "dataset.trajectory.world_up=[0, 0, 1]")
    assert cfg["dataset"]["noise"]["sigma_px"] == 0.25
    assert cfg["dataset"]["trajectory"]["world_up"] == [0, 0, 1]
    with pytest.raises(KeyError):
        apply_override(cfg, "dataset.noise.sigmaa=1")
    with pytest.raises(ValueError):
        apply_override(cfg, "no_equals_sign")


def test_deep_merge_replaces_lists_and_merges_dicts():
    out = deep_merge({"a": {"x": 1, "y": [1, 2]}, "b": 1}, {"a": {"y": [3]}})
    assert out == {"a": {"x": 1, "y": [3]}, "b": 1}


def test_config_hash_is_key_order_independent():
    assert config_hash({"a": 1, "b": {"c": 2, "d": 3}}) == config_hash({"b": {"d": 3, "c": 2}, "a": 1})


def test_named_streams_are_deterministic_and_independent():
    a1 = stream_rng(42, "points").random(5)
    a2 = stream_rng(42, "points").random(5)
    b = stream_rng(42, "noise").random(5)
    c = stream_rng(43, "points").random(5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)
    assert not np.allclose(a1, c)


def test_stream_rng_rejects_bad_seeds():
    with pytest.raises(TypeError):
        stream_rng(1.5, "x")
    with pytest.raises(ValueError):
        stream_rng(-1, "x")
