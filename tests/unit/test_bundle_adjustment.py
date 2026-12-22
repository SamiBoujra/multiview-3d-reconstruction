"""Bundle adjustment: exactness, gauge, chi-square, SciPy agreement, losses, intrinsics, observability."""

import numpy as np
import pytest

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.datasets.tracks import dense_tracks
from mv3d.evaluation.alignment import umeyama
from mv3d.geometry.rotations import so3_exp
from mv3d.optimization.bundle_adjustment import (
    bundle_adjust, observation_arrays, robust_rho, robust_weight,
)
from mv3d.optimization.observability import full_jacobian, null_space_dimension
from mv3d.optimization.scipy_reference import scipy_bundle_adjust


def _problem(make_cfg, *overrides, seed=0):
    ds = generate_synthetic_dataset(make_cfg("dataset.scene.num_points=120", *overrides))
    tr = dense_tracks(ds)
    cams = [PinholeCamera.from_dataset_camera(k) for k in ds.cameras]
    rng = np.random.default_rng(seed)
    init = [cams[0]] + [c.with_pose(so3_exp(rng.normal(0, 0.01, 3)) @ c.R_cw, c.t_cw + rng.normal(0, 0.05, 3))
                        for c in cams[1:]]
    X0 = ds.points3d + rng.normal(0, 0.03, ds.points3d.shape)
    return ds, cams, init, X0, observation_arrays(tr.mask, tr.uv)


def _centers(cams):
    return np.stack([c.center for c in cams])


def test_noise_free_converges_to_truth_and_keeps_gauge(make_cfg):
    ds, cams, init, X0, (ci, pi, uv) = _problem(make_cfg)
    res = bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0], scale_camera=1)
    assert res.final_cost < 1e-16
    sim = umeyama(_centers(res.cameras), _centers(cams))
    assert np.abs(sim.apply(res.points) - ds.points3d).max() < 1e-8
    assert np.array_equal(res.cameras[0].R_cw, init[0].R_cw)  # fixed camera untouched
    assert np.isclose(np.linalg.norm(res.cameras[1].t_cw), np.linalg.norm(init[1].t_cw), rtol=1e-14)


def test_chi_square_and_scipy_agreement(make_cfg):
    sigma = 0.5
    ds, cams, init, X0, (ci, pi, uv) = _problem(make_cfg, f"dataset.noise.sigma_px={sigma}")
    res = bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0], scale_camera=1)
    dof = 2 * ci.size - (6 * len(cams) + 3 * ds.num_points - 7)
    # E[cost] = sigma^2 dof, std = sigma^2 sqrt(2 dof): 5 standard deviations.
    assert abs(res.final_cost / sigma**2 - dof) < 5 * np.sqrt(2 * dof)
    ref = scipy_bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0])
    assert abs(ref["cost"] - res.final_cost) / res.final_cost < 1e-8


@pytest.mark.parametrize("loss", ["huber", "cauchy"])
def test_robust_losses_converge_and_reduce_cost(make_cfg, loss):
    ds, cams, init, X0, (ci, pi, uv) = _problem(make_cfg, "dataset.noise.sigma_px=0.5")
    res = bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0], scale_camera=1, loss=loss)
    assert res.final_cost < res.initial_cost and res.stop_reason in ("ftol", "xtol")
    assert all(np.diff(res.history) <= 0)  # monotone


def test_loss_functions_and_weights():
    s = np.array([0.0, 0.25, 1.0, 4.0, 100.0])
    assert np.array_equal(robust_rho(s, "squared", 1.0), s)
    for loss in ("huber", "cauchy"):
        h = 1e-6
        num = (robust_rho(s + h, loss, 1.0) - robust_rho(s - np.minimum(h, s), loss, 1.0)) / (h + np.minimum(h, s))
        assert np.allclose(robust_weight(s, loss, 1.0), num, rtol=1e-4, atol=1e-6)
        assert np.all(robust_rho(s, loss, 1.0) <= s + 1e-15)
    with pytest.raises(ValueError):
        robust_rho(s, "tukey", 1.0)


def test_intrinsics_recovered_on_two_rings(make_cfg):
    ds, cams, init, X0, (ci, pi, uv) = _problem(make_cfg, "dataset.trajectory.type=multi_ring")
    k = cams[0].intrinsics
    kp = Intrinsics(k.fx * 1.02, k.fy * 0.99, k.cx + 3, k.cy - 2, k.width, k.height)
    pk = [PinholeCamera(kp, c.R_cw, c.t_cw) for c in init]
    res = bundle_adjust(pk, X0, ci, pi, uv, fixed_cameras=[0], scale_camera=1, refine_intrinsics=True,
                        max_iter=200)
    kr = res.cameras[0].intrinsics
    assert np.allclose([kr.fx, kr.fy, kr.cx, kr.cy], [k.fx, k.fy, k.cx, k.cy], atol=1e-6)


def test_observability_single_ring_vs_two_rings(make_cfg):
    out = {}
    for name, ov in (("ring", []), ("two", ["dataset.trajectory.type=multi_ring"])):
        ds = generate_synthetic_dataset(make_cfg("dataset.scene.num_points=60", *ov))
        tr = dense_tracks(ds)
        cams = [PinholeCamera.from_dataset_camera(k) for k in ds.cameras]
        ci, pi, _ = observation_arrays(tr.mask, tr.uv)
        out[name] = [null_space_dimension(full_jacobian(cams, ds.points3d, ci, pi, wi))[0] for wi in (False, True)]
    assert out["ring"] == [7, 9]  # similarity gauge; +2 intrinsics ambiguities on one ring
    assert out["two"] == [7, 7]


def test_rejects_bad_inputs(make_cfg):
    ds, cams, init, X0, (ci, pi, uv) = _problem(make_cfg)
    with pytest.raises(ValueError):
        bundle_adjust(init, X0, ci, pi, uv, loss="l1")
    with pytest.raises(ValueError):
        bundle_adjust(init, X0, ci, pi, uv, fixed_cameras=[0], scale_camera=0)
    X_bad = X0.copy()
    X_bad[0] = cams[0].center + 10 * (cams[0].center - X0[0])  # behind camera 0
    with pytest.raises(ValueError):
        bundle_adjust(init, X_bad, ci, pi, uv)
