"""Plane-sweep MVS, plane families, fusion, dominant planes and dense metrics."""

import numpy as np
import pytest

from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.config import load_config
from mv3d.datasets.rendered import render_scene
from mv3d.datasets.synthetic import build_cameras
from mv3d.evaluation.dense import cloud_metrics, depth_metrics, observed_surface_samples
from mv3d.mvs.fusion import fuse_depth_maps, voxel_downsample
from mv3d.mvs.plane_sweep import fronto_family, plane_sweep, world_plane_family
from mv3d.mvs.planes import dominant_planes, orient_towards
from mv3d.mvs.views import select_sources
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def small_scene():
    """Rendered scene at 320x240 (f = 400): ring 0 views 0, 1, 15 and upper-ring views 16, 31."""
    cfg = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    cam = cfg["dataset"]["camera"]
    cam.update({"width": 320, "height": 240, "fx": 400.0, "fy": 400.0, "cx": 159.5, "cy": 119.5})
    cams_all = [PinholeCamera.from_dataset_camera(c) for c in build_cameras(cfg["dataset"])]
    cams = [cams_all[i] for i in (0, 1, 15, 16, 31)]
    return render_scene(cfg, cams), cams


def test_world_plane_family_depths_lie_on_the_world_plane(small_scene):
    _, cams = small_scene
    cam = cams[3]  # upper ring, 2.5 m high
    fam = world_plane_family(cam, [0, 0, 1], -0.6, 0.2, 5)
    uv = np.array([[100.0, 200.0], [160.0, 230.0]])
    x = np.column_stack([uv, np.ones(2)]) @ cam.intrinsics.K_inv.T
    for delta, h in zip(fam.deltas, np.linspace(-0.6, 0.2, 5)):
        Z = delta / (x @ fam.normal)
        X = cam.backproject(uv, Z)
        assert np.allclose(X[:, 2], h, atol=1e-9)


def test_plane_sweep_depth_and_ground_family(small_scene):
    sc, cams = small_scene
    ref, srcs = 3, [4, 0, 1]  # upper-ring reference; half resolution doubles the errors of full size
    zg = sc.views[ref].depth
    fr = fronto_family(2.0, 7.5, 128)
    gr = world_plane_family(cams[ref], [0, 0, 1], -0.7, 0.45, 64, "ground")
    args = (cams[ref], sc.views[ref].image, [cams[j] for j in srcs], [sc.views[j].image for j in srcs])
    d1 = plane_sweep(*args, [fr], window=7, threads=2)
    d2 = plane_sweep(*args, [fr, gr], window=7, threads=2)
    m1, m2 = depth_metrics(d1.depth, zg), depth_metrics(d2.depth, zg)
    ground = sc.views[ref].face_id == 0
    g1 = depth_metrics(d1.depth, zg, ground)["median_abs_err_m"]
    g2 = depth_metrics(d2.depth, zg, ground)["median_abs_err_m"]
    assert m2["density"] > 0.5
    assert m2["median_abs_err_m"] < 0.02  # measured 10.8 mm (fronto only: 26.5 mm)
    assert g2 < 0.5 * g1  # ground: measured 9.1 vs 35.1 mm
    assert set(np.unique(d2.family)) <= {-1, 0, 1}
    with pytest.raises(ValueError):
        plane_sweep(*args, [fr], aggregation="median")


def test_fusion_keeps_consistent_points_and_rejects_a_wrong_view(small_scene):
    sc, cams = small_scene
    depths = [np.where(np.isfinite(v.depth), v.depth, np.nan).astype(np.float32) for v in sc.views]
    nbrs = [[j for j in range(len(cams)) if j != i] for i in range(len(cams))]
    fc = fuse_depth_maps(cams, depths, nbrs, min_consistent=1)
    from mv3d.datasets.rendered import point_to_surface_distance

    d = point_to_surface_distance(sc.faces, fc.points)
    assert np.median(d) < 1e-3
    bad = [x.copy() for x in depths]
    bad[0] *= 1.05  # view 0 is 5 % too deep everywhere
    fb = fuse_depth_maps(cams, bad, nbrs, min_consistent=1)
    assert np.sum(fb.view == 0) < 0.02 * np.sum(fc.view == 0)  # measured 1.5 % (grazing ground)


def test_dominant_planes_and_orientation():
    rng = np.random.default_rng(0)
    a = np.column_stack([rng.uniform(-1, 1, (400, 2)), rng.normal(0, 0.002, 400) - 0.6])  # z = -0.6
    b = np.column_stack([rng.normal(0, 0.002, 200) + 0.5, rng.uniform(-1, 1, (200, 2))])  # x = 0.5
    pl = dominant_planes(np.vstack([a, b, rng.uniform(-1, 1, (50, 3))]), 2, 0.01, rng)
    assert len(pl) == 2
    g = orient_towards(pl[0], [0, 0, 3])
    assert np.degrees(np.arccos(g.normal @ [0, 0, 1])) < 1.0 and abs(g.offset + 0.6) < 0.005
    assert abs(abs(pl[1].normal[0]) - 1) < 1e-3


def test_cloud_metrics_and_sources(small_scene):
    sc, cams = small_scene
    gt = observed_surface_samples(cams, [v.depth for v in sc.views], stride=4, min_views=2, voxel=0.02)
    m = cloud_metrics(gt, sc.faces, gt, (0.002,))
    assert m["precision_2mm"] > 0.999 and m["recall_2mm"] == 1.0
    shifted = gt + np.array([0, 0, 0.01])
    ms = cloud_metrics(shifted, sc.faces, gt, (0.005,))
    assert ms["precision_5mm"] < m["precision_2mm"]
    P, _ = voxel_downsample(gt, 0.1)
    assert len(P) < len(gt)
    src = select_sources(cams, 0, np.zeros(3), 2)
    assert set(src) <= {1, 2, 3, 4} and len(src) == 2
