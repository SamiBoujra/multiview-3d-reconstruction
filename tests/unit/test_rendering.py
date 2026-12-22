"""Renderer: exact geometry, sub-pixel alignment, determinism."""

import numpy as np
import pytest

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.core.config import load_config
from mv3d.datasets.rendered import Face, point_to_surface_distance, ray_face_hit, render_scene, render_view, transfer
from mv3d.datasets.synthetic import build_cameras
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def small_scene():
    cfg = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    cfg["dataset"]["trajectory"]["rings"] = [[4, 0.5, 0.0], [4, 2.5, 45.0]]
    cams = [PinholeCamera.from_dataset_camera(c) for c in build_cameras(cfg["dataset"])]
    return cfg, cams, render_scene(cfg, cams)


def test_faces_point_outwards_and_scene_is_deterministic(small_scene):
    cfg, cams, sc = small_scene
    for f in sc.faces:
        if f.name != "ground":
            centre = f.corners.mean(0)
            box_c = np.asarray(cfg["render"]["scene"]["boxes"][int(f.name[3])]["center_m"])
            assert f.normal @ (centre - box_c) > 0
    sc2 = render_scene(cfg, cams)
    assert all(np.array_equal(a.image, b.image) for a, b in zip(sc.views, sc2.views))


def test_depth_map_matches_exact_ray_queries(small_scene):
    _, cams, sc = small_scene
    v = sc.views[0]
    rng = np.random.default_rng(0)
    uv = np.column_stack([rng.integers(0, 640, 500), rng.integers(0, 480, 500)]).astype(float)
    X, fid, z = ray_face_hit(sc.faces, cams[0], uv)
    zr = v.depth[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    ok = np.isfinite(zr)
    assert np.array_equal(fid, v.face_id[uv[:, 1].astype(int), uv[:, 0].astype(int)])
    assert np.allclose(zr[ok], z[ok], rtol=0, atol=1e-12)
    assert point_to_surface_distance(sc.faces, X[ok]).max() < 1e-12


def test_transfer_round_trip(small_scene):
    _, cams, sc = small_scene
    uv = np.random.default_rng(1).uniform([0, 0], [639, 479], (500, 2))
    uv_b, vis = transfer(sc.faces, cams[0], cams[1], uv)
    back, vis2 = transfer(sc.faces, cams[1], cams[0], uv_b[vis])
    assert vis.sum() > 50 and np.abs(back[vis2] - uv[vis][vis2]).max() < 1e-9


@pytest.mark.parametrize("supersample", [1, 2])
def test_subpixel_alignment_of_rendered_blob(supersample):
    h = w = 401
    yy, xx = np.mgrid[0:h, 0:w]
    s0, t0 = 200.3, 150.7
    tex = (200 * np.exp(-((xx - s0) ** 2 + (yy - t0) ** 2) / (2 * 10.0**2))).astype(np.float32)
    face = Face(np.array([-0.4, -0.4, 4.0]), np.array([0.002, 0, 0]), np.array([0, 0.002, 0]), tex, 1.0)
    cam = PinholeCamera(Intrinsics(800, 800, 320, 240, 640, 480), np.eye(3), np.zeros(3))
    img = render_view([face], cam, supersample, 0.0, 0.0, np.random.default_rng(0)).image.astype(float)
    gt = cam.project((face.P0 + s0 * face.e_s + t0 * face.e_t)[None]).uv[0]
    u0, v0 = np.rint(gt).astype(int)
    P = img[v0 - 20:v0 + 21, u0 - 20:u0 + 21]
    py, px = np.mgrid[v0 - 20:v0 + 21, u0 - 20:u0 + 21]
    c = np.array([(P * px).sum(), (P * py).sum()]) / P.sum()
    assert np.abs(c - gt).max() < 0.01  # uint8 rounding only
