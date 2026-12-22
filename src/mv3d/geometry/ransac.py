"""Generic, seeded RANSAC with adaptive termination and a final least-squares refit.

The number of iterations needed to draw one all-inlier sample of size ``s``
with probability ``p`` when the inlier ratio is ``w`` is
``k = log(1 - p) / log(1 - w^s)``; it is updated whenever a better model is
found. Determinism: every sample comes from the caller's ``numpy`` Generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class RansacResult:
    model: Any
    inliers: np.ndarray  # (N,) bool
    num_iterations: int
    num_inliers: int


def required_iterations(inlier_ratio: float, sample_size: int, confidence: float) -> float:
    w_s = inlier_ratio ** sample_size
    if w_s >= 1:
        return 1.0
    denom = np.log1p(-w_s)  # log1p: 1 - w_s rounds to 1 when w_s < ~1e-16
    if denom == 0.0:
        return np.inf
    return np.log1p(-confidence) / denom


def ransac(num_data: int, sample_size: int,
           fit: Callable[[np.ndarray], Any | None],
           residuals: Callable[[Any], np.ndarray],
           threshold: float, rng: np.random.Generator,
           confidence: float = 0.999, max_iterations: int = 10_000,
           refit_rounds: int = 2) -> RansacResult:
    """``fit(indices) -> model | None``; ``residuals(model) -> (num_data,)`` non-negative errors.

    A datum is an inlier when ``residual <= threshold``. Ties in inlier count are
    broken by the lower sum of truncated squared residuals (MSAC-style score).
    """
    if num_data < sample_size:
        return RansacResult(None, np.zeros(num_data, bool), 0, 0)
    best_model, best_inl, best_score = None, np.zeros(num_data, bool), np.inf
    k_needed, it = float(max_iterations), 0
    thr2 = threshold**2
    while it < min(k_needed, max_iterations):
        it += 1
        idx = rng.choice(num_data, size=sample_size, replace=False)
        model = fit(idx)
        if model is None:
            continue
        models = model if isinstance(model, list) else [model]
        for m in models:
            r = residuals(m)
            r2 = np.where(np.isfinite(r), r**2, np.inf)
            inl = r2 <= thr2
            score = np.minimum(r2, thr2).sum()
            if inl.sum() > best_inl.sum() or (inl.sum() == best_inl.sum() and score < best_score):
                best_model, best_inl, best_score = m, inl, score
                k_needed = required_iterations(inl.mean(), sample_size, confidence)
    # Local optimisation: refit on all inliers, re-classify.
    for _ in range(refit_rounds):
        if best_inl.sum() < sample_size:
            break
        m = fit(np.flatnonzero(best_inl))
        if m is None or isinstance(m, list):
            break
        r = residuals(m)
        inl = np.isfinite(r) & (r <= threshold)
        if inl.sum() < best_inl.sum():
            break
        best_model, best_inl = m, inl
    return RansacResult(best_model, best_inl, it, int(best_inl.sum()))
