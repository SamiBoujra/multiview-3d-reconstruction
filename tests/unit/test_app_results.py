"""Results layer of the desktop application (Qt-free, runs in the CPU CI).

Synthetic fixtures check the table builders and the bundle loader; the checks against the real demo
bundle and the original experiment outputs are skipped when those are not present.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from mv3d.app.results import tables as T
from mv3d.app.results.bundle import BUNDLE_VERSION, REPO_ROOT, BundleError, DemoBundle, locate_bundle
from mv3d.app.results.catalog import METHODS, PARAMETERS, method_label

REAL_BUNDLE = locate_bundle()
STEREO_SUMMARY = REPO_ROOT / "outputs" / "experiments" / "phase6" / "stereo" / "summary.json"


# ----------------------------------------------------------------------------- table builders
def test_pareto_front_minimises_both_coordinates():
    pts = [(1.0, 5.0), (2.0, 1.0), (3.0, 3.0), (0.5, 9.0), (math.nan, 0.1), (2.0, 1.0)]
    front = T.pareto_front(pts)
    assert 2 not in front  # dominated by (2, 1)
    assert 4 not in front  # NaN coordinates are ignored
    assert [pts[i][0] for i in front] == sorted(pts[i][0] for i in front)
    assert {0, 3} <= set(front) and (1 in front or 5 in front)


def _stat(v, n=1):
    return {"mean": v, "median": v, "n": n}


def test_middlebury_reads_only_the_pooled_group():
    summary = {"middlebury": {"raft_sceneflow": {
        "middlebury|all": {"epe": _stat(1.5, 15), "bad3": _stat(0.05, 15)},
        "middlebury|Adirondack": {"epe": _stat(99.0), "bad3": _stat(0.9)},
        "middlebury|Adirondack|all": {"epe": _stat(98.0), "bad3": _stat(0.8)}}}}
    rows = T.middlebury(summary)
    assert len(rows) == 1
    assert rows[0]["pairs"] == 15 and rows[0]["epe"] == 1.5 and rows[0]["bad3"] == 0.05


def _rec(study, variant, metric, value, group="", seed=4000):
    return {"study": study, "variant": variant, "metric": metric, "value": str(value), "group": group,
            "trial": "0", "seed": str(seed)}


def test_dense_records_normalise_all_phases():
    src = {
        "phase4": [_rec("mvs", "fused_ground_truth", "fscore_5mm", 0.8, "min_consistent=2"),
                   _rec("mvs", "sparse_sfm", "fscore_5mm", 0.01),
                   _rec("matching", "sift", "fscore_5mm", 1.0)],  # not a dense row
        "phase5": [_rec("fusion", "pm_init_sweep_sfm", "fscore_5mm", 0.85, "min_consistent=2")],
        "phase6_reconstruction": [_rec("reconstruction", "raft_ft_full_ground_truth", "fscore_5mm", 0.9,
                                       "min_consistent=2", 4001),
                                  _rec("reconstruction", "raft_ft_full_ground_truth", "fscore_5mm", 0.7,
                                       "min_consistent=3", 4001),
                                  _rec("reconstruction", "setup", "registered", 32)]}
    recs = T.dense_records(src)
    got = {(r["record_set"], r["method"], r["pose"], r["min_consistent"]) for r in recs}
    assert got == {("phase4", "plane_sweep", "ground_truth", "2"), ("phase4", "sparse_sfm", "sfm", ""),
                   ("phase5", "patchmatch", "sfm", "2"), ("phase6_reconstruction", "raft_ft_full", "ground_truth", "2"),
                   ("phase6_reconstruction", "raft_ft_full", "ground_truth", "3")}
    gt = T.dense_table(recs, tau_mm=5, pose="ground_truth")
    assert {(r["method"], r["fscore"]) for r in gt} == {("plane_sweep", 0.8), ("raft_ft_full", 0.9)}
    sfm = T.dense_table(recs, tau_mm=5, pose="sfm")
    assert {r["method"] for r in sfm} == {"patchmatch", "sparse_sfm"}  # sparse SfM has no fusion setting
    only6 = T.dense_table(recs, pose="ground_truth", record_sets=["phase6_reconstruction"])
    assert [r["method"] for r in only6] == ["raft_ft_full"]


def test_write_csv_keeps_exact_values(tmp_path):
    p = T.write_csv([{"a": 0.123456789012, "b": "x"}, {"a": 2, "b": "y"}], tmp_path / "t.csv")
    text = p.read_text(encoding="utf-8").splitlines()
    assert text[0] == "a,b" and text[1].startswith("0.123456789012")


def test_catalogue_labels_views_and_training():
    for key, m in METHODS.items():
        assert m.views, key  # every method states its number of views / sources
        assert method_label(key) == m.label
    for key in ("superpoint_lightglue", "sift_lightglue"):
        if key in METHODS:
            assert "pretrained" in METHODS[key].training.lower() or "authors" in METHODS[key].training.lower()


# ----------------------------------------------------------------------------- bundle loader
def _mini_bundle(root, version=BUNDLE_VERSION):
    (root / "clouds").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"bundle_version": version, "git_commit": "abc1234",
                                                    "sources": {"clouds/c": {"path": "x", "sha256": "0" * 64,
                                                                             "bytes": 1}}}))
    rng = np.random.default_rng(0)
    P = rng.uniform(-2.5, 2.5, (500, 3))
    lo = P.min(0)
    scale = (P.max(0) - lo) / 65535.0
    np.savez_compressed(root / "clouds" / "q.npz", points_q=np.round((P - lo) / scale).astype(np.uint16),
                        origin=lo, scale=scale, dist=np.full(500, 0.004, np.float16), grey=np.zeros(500, np.uint8))
    np.savez_compressed(root / "clouds" / "f.npz", points=P.astype(np.float32), dist=np.zeros(500, np.float32),
                        grey=np.zeros(500, np.uint8))
    (root / "clouds" / "index.json").write_text(json.dumps([{"key": "q"}, {"key": "f"}]))
    return P, scale


def test_bundle_dequantises_lite_clouds(tmp_path):
    P, scale = _mini_bundle(tmp_path)
    b = DemoBundle(tmp_path)
    q, f = b.cloud("q"), b.cloud("f")
    assert q["points"].dtype == np.float32 and q["dist"].dtype == np.float32
    assert np.max(np.abs(q["points"] - P)) <= scale.max() / 2 + 1e-6
    assert np.allclose(f["points"], P, atol=1e-6)
    assert b.git_commit == "abc1234" and b.provenance("clouds/c").startswith("x (sha256 000000000000")
    with pytest.raises(BundleError):
        b.json("missing.json")


def test_bundle_version_and_location(tmp_path, monkeypatch):
    _mini_bundle(tmp_path / "old", version=BUNDLE_VERSION + 99)
    with pytest.raises(BundleError):
        DemoBundle(tmp_path / "old")
    with pytest.raises(BundleError):
        DemoBundle(tmp_path / "nothing")
    _mini_bundle(tmp_path / "env")
    monkeypatch.setenv("MV3D_DEMO_BUNDLE", str(tmp_path / "env"))
    assert locate_bundle() == tmp_path / "env"
    assert locate_bundle(tmp_path / "old") == tmp_path / "old"  # explicit argument wins


# ----------------------------------------------------------------------------- the real bundle
real = pytest.mark.skipif(REAL_BUNDLE is None, reason="no demo bundle (scripts/build_demo_bundle.py)")


@real
def test_real_bundle_tables_match_the_saved_results():
    b = DemoBundle(REAL_BUNDLE)
    s = b.summary("phase6_stereo")
    mb = {r["method"]: r for r in T.middlebury(s)}
    assert mb and all(r["pairs"] == 15 for r in mb.values())
    acc = {r["method"]: r for r in T.stereo_accuracy(s, "test")}
    # Phase 6 report line 16 said 2.8 % (the robustness 'none' level); the saved test-split mean is 5.8 %.
    assert acc["tiny_scratch"]["bad3_incl_missing"] == pytest.approx(0.0578, abs=5e-4)
    assert acc["raft_ft_full"]["bad3_incl_missing"] < acc["raft_sceneflow"]["bad3_incl_missing"]
    for key, n in PARAMETERS.items():
        for dev in ("cuda", "cpu"):
            t = s["timing"].get(f"{key}@{dev}")
            if t:
                assert t["all"]["parameters"]["mean"] == n, key
    recs = T.dense_records({n: b.records(n) for n in ("phase6_reconstruction",)})
    row = [r for r in T.dense_table(recs, 5, "ground_truth") if r["method"] == "raft_ft_full" and r["scene"] == 4001]
    assert row and row[0]["fscore"] == pytest.approx(0.9258843328778792, rel=1e-12)


@real
@pytest.mark.skipif(not STEREO_SUMMARY.exists(), reason="original Phase 6 outputs not present")
def test_real_bundle_summary_is_a_faithful_copy():
    b = DemoBundle(REAL_BUNDLE)
    orig = json.loads(STEREO_SUMMARY.read_text())
    assert b.summary("phase6_stereo")["accuracy"] == orig["accuracy"]
    assert b.summary("phase6_stereo")["timing"] == orig["timing"]
