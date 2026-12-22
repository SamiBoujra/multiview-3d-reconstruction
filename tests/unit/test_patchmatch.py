"""PatchMatch MVS (slanted planes) and normal metrics.

Bounds are set from measurements on the half-resolution scene (320x240, f = 400), where
errors are about twice those at full size; the values measured when the tests were
written are given next to each assertion.
"""

import numpy as np
import pytest

from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.config import load_config
from mv3d.datasets.rendered import build_scene_faces, render_scene
from mv3d.datasets.synthetic import build_cameras
from mv3d.evaluation.dense import depth_metrics, ground_truth_normals, normal_metrics
from mv3d.mvs.patchmatch import patchmatch, random_normals
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def small_scene():
    """Rendered scene at 320x240 (f = 400): ring 0 views 0, 1, 15 and upper-ring views 16, 31."""
    cfg = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    cfg["dataset"]["camera"].update({"width": 320, "height": 240, "fx": 400.0, "fy": 400.0, "cx": 159.5, "cy": 119.5})
    cams_all = [PinholeCamera.from_dataset_camera(c) for c in build_cameras(cfg["dataset"])]
    cams = [cams_all[i] for i in (0, 1, 15, 16, 31)]
    return render_scene(cfg, cams), cams


def _args(sc, cams, ref=3, srcs=(4, 0, 1)):
    return (cams[ref], sc.views[ref].image, [cams[j] for j in srcs], [sc.views[j].image for j in srcs], 2.0, 7.5)


def test_random_normals_lie_in_the_cone_and_face_the_camera():
    rng = np.random.default_rng(0)
    rays = np.column_stack([rng.uniform(-0.5, 0.5, (2000, 2)), np.ones(2000)])
    n = random_normals(rays, 30.0, rng)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    a = -rays / np.linalg.norm(rays, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(np.sum(n * a, axis=1), -1, 1)))
    assert ang.max() <= 30.0 + 1e-6 and ang.max() > 25.0  # fills the cone
    assert np.all(np.sum(n * rays, axis=1) < 0)


def test_true_planes_are_kept(small_scene):
    """Started from the exact depth and normals, one iteration must not move the correct
    planes (measured: median error 0, normal error 0 deg; 5.7 % of pixels end > 5 cm off,
    where an ambiguous window prefers a wrong plane)."""
    sc, cams = small_scene
    v = sc.views[3]
    gn = ground_truth_normals(sc.faces, cams[3], v.face_id)
    r = patchmatch(*_args(sc, cams), iterations=1, init=(np.where(np.isfinite(v.depth), v.depth, np.nan), gn),
                   threads=2)
    m = depth_metrics(r.depth, v.depth)
    assert m["median_abs_err_m"] < 1e-4
    assert m["est_over_50mm"] < 0.1
    assert normal_metrics(r.normal, gn, np.isfinite(r.depth))["normal_median_deg"] < 0.5


def test_random_init_converges(small_scene):
    """6 iterations from random planes (measured: density 0.90, within 20 mm 0.55, against
    0.06 after one iteration; normal median 11.8 deg)."""
    sc, cams = small_scene
    v = sc.views[3]
    trace = {}

    def cb(it, d, n, cost):
        trace[it] = depth_metrics(np.where(1 - cost >= 0.5, d, np.nan), v.depth)["within_20mm"]

    r = patchmatch(*_args(sc, cams), iterations=6, threads=2, callback=cb)
    assert sorted(trace) == list(range(7))
    m = depth_metrics(r.depth, v.depth)
    assert m["density"] > 0.7 and m["within_20mm"] > 0.4
    assert trace[6] > 5 * trace[1]
    gn = ground_truth_normals(sc.faces, cams[3], v.face_id)
    assert normal_metrics(r.normal, gn, np.isfinite(r.depth))["normal_median_deg"] < 20.0


def test_patchmatch_arguments(small_scene):
    sc, cams = small_scene
    a = _args(sc, cams)
    with pytest.raises(ValueError):
        patchmatch(*a[:4], 7.5, 2.0)
    with pytest.raises(ValueError):
        patchmatch(*a, window=10)
    with pytest.raises(ValueError):
        patchmatch(*a, far=4)
    with pytest.raises(ValueError):
        patchmatch(a[0], a[1], a[2], a[3][:1], 2.0, 7.5)


def test_normal_metrics_and_ground_truth_normals(small_scene):
    sc, cams = small_scene
    v = sc.views[3]
    gn = ground_truth_normals(sc.faces, cams[3], v.face_id)
    ok = v.face_id >= 0
    assert np.all(np.isnan(gn[~ok])) and np.allclose(np.linalg.norm(gn[ok], axis=1), 1.0)
    ground = v.face_id == 0
    assert np.allclose(gn[ground] @ cams[3].R_cw, [0, 0, 1])  # back in the world: +z
    e = np.cross(np.where(ok[..., None], gn, 1.0), [0.3, 0.5, 0.8])  # perpendicular to each normal
    e /= np.linalg.norm(e, axis=-1, keepdims=True)
    tilted = np.cos(np.radians(10)) * gn + np.sin(np.radians(10)) * e  # exactly 10 deg away
    m = normal_metrics(tilted, gn, ok)
    assert m["normal_median_deg"] == pytest.approx(10.0, abs=1e-6)
    assert m["normal_within_20deg"] == 1.0 and m["normal_within_5deg"] == 0.0


def test_fine_noise_is_off_by_default_and_adds_texture():
    cfg = load_config(REPO_ROOT / "configs" / "phase3.yaml")["render"]["scene"]
    a = build_scene_faces(cfg, 4000)
    b = build_scene_faces(cfg | {"fine_noise_dn": 0.0}, 4000)
    c = build_scene_faces(cfg | {"fine_noise_dn": 8.0}, 4000)
    assert all(np.array_equal(x.texture, y.texture) for x, y in zip(a, b))
    d = c[0].texture - a[0].texture
    assert 4.0 < d.std() < 9.0
