"""Images -> reconstruction on a small rendered scene (two rings of 12 views. A single ring stalls
at the 20-inlier registration gate because most tracks have length 2, see docs/phase3_report.md)."""

import numpy as np
import pytest

from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.config import load_config
from mv3d.core.rng import stream_rng
from mv3d.datasets.rendered import point_to_surface_distance, render_scene
from mv3d.datasets.synthetic import build_cameras
from mv3d.evaluation.reconstruction import align_to_ground_truth
from mv3d.geometry.rotations import rotation_error_deg
from mv3d.sfm.pipeline import merge_pipeline_options, run_image_sfm
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def result():
    cfg = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    cfg["dataset"]["trajectory"]["rings"] = [[12, 0.5, 0.0], [12, 2.5, 15.0]]
    cams = [PinholeCamera.from_dataset_camera(c) for c in build_cameras(cfg["dataset"])]
    sc = render_scene(cfg, cams)
    res = run_image_sfm([v.image for v in sc.views], [c.intrinsics for c in cams], stream_rng(5, "t"),
                        cfg["phase3"]["pipeline"])
    return sc, cams, res


def test_all_views_registered_with_small_errors(result):
    sc, cams, res = result
    rec = res.reconstruction
    assert rec.registered.all() and rec.valid_points.sum() > 500
    gtC = np.stack([c.center for c in cams])
    sim = align_to_ground_truth(rec.R_cw, rec.t_cw, rec.registered, gtC)
    rot = [rotation_error_deg(sim.apply_pose(rec.R_cw[v], rec.t_cw[v])[0], cams[v].R_cw) for v in range(len(cams))]
    assert np.max(rot) < 0.5
    d = point_to_surface_distance(sc.faces, sim.apply(rec.points[rec.valid_points]))
    assert np.median(d) < 0.005


def test_pipeline_options_validated():
    with pytest.raises(KeyError):
        merge_pipeline_options({"features": {"nonsense": 1}})
    with pytest.raises(KeyError):
        merge_pipeline_options({"unknown_group": {}})
