"""Umeyama similarity alignment."""

import numpy as np

from mv3d.evaluation.alignment import umeyama
from mv3d.geometry.rotations import random_rotation


def test_recovers_known_similarity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    R = random_rotation(rng)
    s, t = 2.7, np.array([1.0, -2.0, 0.5])
    sim = umeyama(X, s * X @ R.T + t)
    assert abs(sim.s - s) < 1e-12
    assert np.allclose(sim.R, R, atol=1e-12) and np.allclose(sim.t, t, atol=1e-12)


def test_never_returns_reflection():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 3))
    Y = X * np.array([1, 1, -1])  # mirror image: best proper rotation, det = +1
    assert np.linalg.det(umeyama(X, Y).R) > 0


def test_pose_transform_preserves_projection():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5, 3))
    R_cw, t_cw = random_rotation(rng), rng.normal(size=3)
    sim = umeyama(rng.normal(size=(6, 3)), rng.normal(size=(6, 3)))
    Ra, ta = sim.apply_pose(R_cw, t_cw)
    Xc = X @ R_cw.T + t_cw
    Xc2 = sim.apply(X) @ Ra.T + ta
    assert np.allclose(Xc2, sim.s * Xc, atol=1e-12)
