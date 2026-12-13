"""Multi-view triangulation with known cameras.

All solvers are batched over N points observed by up to V cameras; a boolean
``mask (N, V)`` selects which observations exist. Points with fewer than two
observations are returned as NaN.

* :func:`triangulate_dlt` - linear homogeneous DLT on *normalised* coordinates
  (minimises an algebraic error; rows for missing views are zero, which leaves
  ``A^T A`` unchanged, so one batched SVD handles ragged tracks).
* :func:`triangulate_midpoint` - least-squares point closest to all rays
  (minimises the sum of squared perpendicular 3D distances).
* :func:`refine_points` - Levenberg-Marquardt on the pixel reprojection error,
  i.e. the maximum-likelihood estimate under isotropic Gaussian pixel noise.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mv3d.camera.pinhole import PinholeCamera


def _poses(cameras: Sequence[PinholeCamera]) -> tuple[np.ndarray, np.ndarray]:
    return np.stack([c.R_cw for c in cameras]), np.stack([c.t_cw for c in cameras])


def normalized_tracks(cameras: Sequence[PinholeCamera], uv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixels (N, V, 2) -> undistorted normalised coordinates (N, V, 2); NaN where masked out."""
    xn = np.full(uv.shape, np.nan)
    for v, cam in enumerate(cameras):
        m = mask[:, v]
        if m.any():
            xn[m, v], _ = cam.normalized(uv[m, v])
    return xn


def triangulate_dlt(R: np.ndarray, t: np.ndarray, xn: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """DLT triangulation. ``R (V,3,3)``, ``t (V,3)`` world-to-camera; ``xn (N,V,2)`` normalised."""
    N, V = mask.shape
    P = np.concatenate([R, t[:, :, None]], axis=2)  # (V, 3, 4)
    x = np.where(mask[..., None], xn, 0.0)
    A = np.zeros((N, 2 * V, 4))
    A[:, 0::2] = x[:, :, 0:1] * P[None, :, 2] - P[None, :, 0]
    A[:, 1::2] = x[:, :, 1:2] * P[None, :, 2] - P[None, :, 1]
    A *= np.repeat(mask, 2, axis=1)[..., None]
    _, _, Vt = np.linalg.svd(A, full_matrices=A.shape[1] < A.shape[2])  # 2V rows >= 4 unknowns when V >= 2
    Xh = Vt[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = Xh[:, :3] / Xh[:, 3:4]
    X[mask.sum(1) < 2] = np.nan
    return X


def triangulate_midpoint(centers: np.ndarray, dirs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Point minimising ``sum_v |(I - d_v d_v^T)(X - C_v)|^2``.

    ``centers (V,3)``, ``dirs (N,V,3)`` unit world directions. NaN when the rays are
    (near-)parallel or fewer than two exist.
    """
    d = np.where(mask[..., None], dirs, 0.0)
    Pm = np.eye(3)[None, None] - d[..., :, None] * d[..., None, :]  # (N, V, 3, 3)
    Pm *= mask[..., None, None]
    A = Pm.sum(axis=1)
    b = (Pm @ centers[None, :, :, None])[..., 0].sum(axis=1)
    X = np.full((mask.shape[0], 3), np.nan)
    ok = (mask.sum(1) >= 2) & (np.linalg.cond(A) < 1e12)
    X[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return X


def triangulate(cameras: Sequence[PinholeCamera], uv: np.ndarray, mask: np.ndarray,
                method: str = "dlt") -> np.ndarray:
    """Convenience wrapper on pixel tracks: ``method`` in {dlt, midpoint, dlt+lm, midpoint+lm}."""
    xn = normalized_tracks(cameras, uv, mask)
    base, _, refine = method.partition("+")
    if base == "dlt":
        R, t = _poses(cameras)
        X = triangulate_dlt(R, t, xn, mask)
    elif base == "midpoint":
        b = np.concatenate([xn, np.ones(xn.shape[:-1] + (1,))], axis=-1)
        b /= np.linalg.norm(b, axis=-1, keepdims=True)
        R, _ = _poses(cameras)
        dirs = np.einsum("nvi,vij->nvj", b, R)  # R^T b, written row-wise
        X = triangulate_midpoint(np.stack([c.center for c in cameras]), dirs, mask)
    else:
        raise ValueError(f"unknown triangulation method {method!r}")
    if refine == "lm":
        X, _ = refine_points(cameras, uv, mask, X)
    elif refine:
        raise ValueError(f"unknown refinement {refine!r}")
    return X


def _residuals_and_jacobians(cameras, uv, mask, X):
    """Stacked residuals (N, V, 2), Jacobians (N, V, 2, 3) and usable-mask (N, V)."""
    N, V = mask.shape
    r = np.zeros((N, V, 2))
    J = np.zeros((N, V, 2, 3))
    use = mask.copy()
    finite = np.all(np.isfinite(X), axis=1)
    for v, cam in enumerate(cameras):
        z = cam.world_to_camera(np.where(finite[:, None], X, 0.0))[:, 2]
        m = mask[:, v] & finite & (z > 0)
        use[:, v] = m
        if m.any():
            pj = cam.project_with_jacobians(X[m])
            r[m, v] = pj.uv - uv[m, v]
            J[m, v] = pj.d_point
    return r, J, use


def refine_points(cameras: Sequence[PinholeCamera], uv: np.ndarray, mask: np.ndarray, X0: np.ndarray,
                  max_iter: int = 20, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Per-point Levenberg-Marquardt on the pixel reprojection error.

    Returns ``(X, rms_px)``. Points whose initial estimate is NaN or behind any of
    their observing cameras are left unchanged (rms NaN).
    """
    X = np.array(X0, dtype=np.float64, copy=True)
    lam = np.full(X.shape[0], 1e-3)

    def cost(r, use):
        return np.sum(np.where(use[..., None], r, 0.0) ** 2, axis=(1, 2))

    r, J, use = _residuals_and_jacobians(cameras, uv, mask, X)
    active = np.all(np.isfinite(X), axis=1) & (use.sum(1) >= 2) & np.all(use == mask, axis=1)
    c = cost(r, use)
    for _ in range(max_iter):
        if not active.any():
            break
        Jm = J * use[..., None, None]
        H = np.einsum("nvki,nvkj->nij", Jm, Jm)
        g = np.einsum("nvki,nvk->ni", Jm, r)
        # Isotropic damping scaled by the mean eigenvalue of H (trace / 3).
        scale = np.maximum(np.trace(H, axis1=1, axis2=2), 1e-12) / 3.0
        Hd = H + (lam * scale)[:, None, None] * np.eye(3)[None]
        step = np.zeros_like(X)
        step[active] = -np.linalg.solve(Hd[active], g[active][..., None])[..., 0]
        X_new = X + step
        r_new, J_new, use_new = _residuals_and_jacobians(cameras, uv, mask, X_new)
        c_new = cost(r_new, use_new)
        accept = active & np.all(use_new == mask, axis=1) & (c_new <= c)
        X[accept], r[accept], J[accept], c[accept] = X_new[accept], r_new[accept], J_new[accept], c_new[accept]
        lam = np.where(accept, lam * 0.3, lam * 10.0)
        converged = np.linalg.norm(step, axis=1) <= tol * (1.0 + np.linalg.norm(X, axis=1))
        active &= ~(accept & converged) & (lam < 1e10)
    nobs = mask.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(c / (2 * nobs))
    rms[~(np.all(np.isfinite(X), axis=1) & (nobs >= 2))] = np.nan
    return X, rms


def triangulation_angle_deg(centers: np.ndarray, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Largest angle between any two observing rays at each point (degrees)."""
    d = X[:, None, :] - centers[None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    cosm = np.einsum("nvi,nwi->nvw", d, d)
    pair = mask[:, :, None] & mask[:, None, :]
    cosm = np.where(pair, cosm, 1.0)
    return np.degrees(np.arccos(np.clip(cosm.min(axis=(1, 2)), -1, 1)))
