import numpy as np
import pytest

from mv3d.core.rng import stream_rng
from mv3d.geometry.ransac import ransac, required_iterations


def test_required_iterations_formula():
    assert required_iterations(0.5, 8, 0.99) == pytest.approx(np.log(0.01) / np.log(1 - 0.5**8))
    assert required_iterations(1.0, 8, 0.99) == 1.0
    assert required_iterations(0.0, 8, 0.99) == np.inf
    tiny = required_iterations(1 / 491, 8, 0.999)  # 1 - w^8 rounds to 1 without log1p
    assert np.isfinite(tiny) and tiny > 1e20


def test_line_fit_with_outliers_is_deterministic():
    rng = stream_rng(0, "line")
    x = rng.uniform(-1, 1, 200)
    y = 2.0 * x + 0.5 + rng.normal(0, 0.01, 200)
    out = rng.random(200) < 0.4
    y[out] = rng.uniform(-3, 3, out.sum())

    def fit(idx):
        A = np.column_stack([x[idx], np.ones(len(idx))])
        return np.linalg.lstsq(A, y[idx], rcond=None)[0]

    def resid(m):
        return np.abs(y - (m[0] * x + m[1]))

    r1 = ransac(200, 2, fit, resid, 0.05, stream_rng(1, "r"))
    r2 = ransac(200, 2, fit, resid, 0.05, stream_rng(1, "r"))
    np.testing.assert_allclose(r1.model, [2.0, 0.5], atol=0.01)
    np.testing.assert_array_equal(r1.inliers, r2.inliers)
    assert r1.num_iterations == r2.num_iterations
    assert (r1.inliers & out).sum() <= 3
