"""Two-view epipolar geometry.

Convention: the epipolar constraint is ``x2^T F x1 = 0`` for homogeneous pixel
coordinates, and ``x2^T E x1 = 0`` for normalised coordinates, where camera 1's
frame maps to camera 2's frame by ``X_c2 = R_21 X_c1 + t_21`` and
``E = [t_21]_x R_21`` (see :func:`mv3d.geometry.transforms.relative_pose`).
``F = K2^{-T} E K1^{-1}``. Translation from an essential matrix is recovered up
to scale; it is returned with unit norm.

The 8-point solvers use Hartley normalisation (centroid at 0, mean distance
sqrt(2)), which is essential for conditioning with pixel coordinates.
"""

from __future__ import annotations

import numpy as np

from mv3d.geometry.ransac import RansacResult, ransac
from mv3d.geometry.rotations import hat
from mv3d.geometry.triangulation import triangulate_dlt


def _h(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, np.ones(x.shape[:-1] + (1,))], axis=-1)


def hartley_normalization(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x_normalised (N,2), T (3,3))`` with ``x_normalised ~ T x``."""
    c = x.mean(axis=0)
    d = np.linalg.norm(x - c, axis=1).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return (x - c) * s, T


def _eight_point_raw(x1: np.ndarray, x2: np.ndarray) -> np.ndarray | None:
    if x1.shape[0] < 8:
        return None
    n1, T1 = hartley_normalization(x1)
    n2, T2 = hartley_normalization(x2)
    A = np.einsum("ni,nj->nij", _h(n2), _h(n1)).reshape(-1, 9)  # row = kron(x2, x1)
    # Thin SVD is only valid when A has at least as many rows as unknowns; for a
    # minimal 8x9 sample the null vector exists only in the full V.
    _, _, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])
    Fn = Vt[-1].reshape(3, 3)
    return Fn, T1, T2


def fundamental_8point(uv1: np.ndarray, uv2: np.ndarray) -> np.ndarray | None:
    """Normalised 8-point algorithm with rank-2 enforcement; ``||F||_F = 1``."""
    out = _eight_point_raw(uv1, uv2)
    if out is None:
        return None
    Fn, T1, T2 = out
    U, S, Vt = np.linalg.svd(Fn)
    Fn = U @ np.diag([S[0], S[1], 0.0]) @ Vt
    F = T2.T @ Fn @ T1
    return F / np.linalg.norm(F)


def essential_8point(xn1: np.ndarray, xn2: np.ndarray, enforce: bool = True) -> np.ndarray | None:
    """8-point on normalised coordinates.

    ``enforce=True`` projects onto the essential manifold (singular values
    (1, 1, 0)); ``enforce=False`` only enforces rank 2 (a "calibrated fundamental
    matrix"). With a narrow field of view the data constrain the singular-value
    ratio poorly, so the projection can degrade the epipolar fit substantially;
    hypothesis scoring therefore uses the rank-2 form (see :func:`estimate_relative_pose`).
    """
    out = _eight_point_raw(xn1, xn2)
    if out is None:
        return None
    En, T1, T2 = out
    U, S, Vt = np.linalg.svd(En)
    En = U @ np.diag([S[0], S[1], 0.0]) @ Vt
    E = T2.T @ En @ T1
    U, S, Vt = np.linalg.svd(E)
    if enforce:
        return U @ np.diag([1.0, 1.0, 0.0]) @ Vt
    return E / np.linalg.norm(E)


def project_to_essential(E: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def essential_from_pose(R_21: np.ndarray, t_21: np.ndarray) -> np.ndarray:
    return hat(t_21) @ R_21


def fundamental_from_essential(E: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    return np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)


def decompose_essential(E: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four ``(R_21, t_21)`` candidates (``|t| = 1``) consistent with ``E``."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    Ra, Rb = U @ W @ Vt, U @ W.T @ Vt
    t = U[:, 2]
    return [(Ra, t), (Ra, -t), (Rb, t), (Rb, -t)]


def recover_pose(E: np.ndarray, xn1: np.ndarray, xn2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose the decomposition that puts most triangulated points in front of both
    cameras. Returns ``(R_21, t_21 (unit), in_front mask)``."""
    best = None
    xn = np.stack([xn1, xn2], axis=1)
    mask = np.ones(xn.shape[:2], bool)
    for R, t in decompose_essential(E):
        Rs = np.stack([np.eye(3), R])
        ts = np.stack([np.zeros(3), t])
        X = triangulate_dlt(Rs, ts, xn, mask)
        z1 = X[:, 2]
        z2 = (X @ R.T + t)[:, 2]
        front = np.isfinite(z1) & (z1 > 0) & (z2 > 0)
        if best is None or front.sum() > best[2].sum():
            best = (R, t, front)
    return best


def sampson_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """First-order geometric distance (same units as the inputs) of each correspondence
    to the epipolar constraint: ``sqrt( (x2^T F x1)^2 / (|F x1|_{12}^2 + |F^T x2|_{12}^2) )``."""
    h1, h2 = _h(x1), _h(x2)
    Fx1 = h1 @ F.T
    Ftx2 = h2 @ F
    num = np.einsum("ni,ni->n", h2, Fx1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(num / den)


def signed_sampson(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Signed version of :func:`sampson_distance` (a smooth residual for least squares)."""
    h1, h2 = _h(x1), _h(x2)
    Fx1 = h1 @ F.T
    Ftx2 = h2 @ F
    num = np.einsum("ni,ni->n", h2, Fx1)
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / np.sqrt(den)


def essential_ransac(xn1: np.ndarray, xn2: np.ndarray, threshold: float, rng: np.random.Generator,
                     confidence: float = 0.999, max_iterations: int = 10_000) -> RansacResult:
    """RANSAC over 8-point samples scored with rank-2 (non-projected) hypotheses.

    ``threshold`` is a Sampson distance in normalised units (pixel threshold divided
    by the focal length). ``result.model`` is a rank-2 matrix, not yet essential.
    """
    return ransac(xn1.shape[0], 8, lambda idx: essential_8point(xn1[idx], xn2[idx], enforce=False),
                  lambda E: sampson_distance(E, xn1, xn2), threshold, rng,
                  confidence=confidence, max_iterations=max_iterations)


def _sphere_basis(t: np.ndarray) -> np.ndarray:
    """3x2 orthonormal basis of the tangent plane of the unit sphere at ``t``."""
    a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
    b1 = np.cross(t, a)
    b1 /= np.linalg.norm(b1)
    return np.stack([b1, np.cross(t, b1)], axis=1)


def refine_relative_pose(R_21: np.ndarray, t_21: np.ndarray, xn1: np.ndarray, xn2: np.ndarray,
                         max_iter: int = 50, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, float]:
    """Levenberg-Marquardt on the signed Sampson residuals over the 5-DOF relative pose.

    Parametrisation: ``R <- Exp(dtheta) R`` and ``t <- normalize(t + B da)`` with ``B``
    a tangent basis at ``t``. The Jacobian is computed by central differences
    (step 1e-7; truncation O(h^2) ~ 1e-14, rounding O(eps/h) ~ 1e-9 relative),
    sufficient for an optimiser (accuracy is judged on the result, not the Jacobian).
    Returns ``(R, t (unit), rms Sampson residual in normalised units)``.
    """
    from mv3d.geometry.rotations import so3_exp

    def apply(R, t, d):
        tn = t + _sphere_basis(t) @ d[3:]
        return so3_exp(d[:3]) @ R, tn / np.linalg.norm(tn)

    def res(R, t):
        return signed_sampson(hat(t) @ R, xn1, xn2)

    R, t = R_21.copy(), t_21 / np.linalg.norm(t_21)
    r = res(R, t)
    cost, lam, h = float(r @ r), 1e-3, 1e-7
    for _ in range(max_iter):
        J = np.empty((r.size, 5))
        for k in range(5):
            d = np.zeros(5)
            d[k] = h
            J[:, k] = (res(*apply(R, t, d)) - res(*apply(R, t, -d))) / (2 * h)
        H, g = J.T @ J, J.T @ r
        step = -np.linalg.solve(H + lam * np.trace(H) / 5.0 * np.eye(5), g)
        Rn, tn = apply(R, t, step)
        rn = res(Rn, tn)
        cn = float(rn @ rn)
        if cn <= cost:
            R, t, r, cost = Rn, tn, rn, cn
            lam *= 0.3
            if np.linalg.norm(step) < tol:
                break
        else:
            lam *= 10.0
            if lam > 1e10:
                break
    return R, t, float(np.sqrt(cost / r.size))


def estimate_relative_pose(xn1: np.ndarray, xn2: np.ndarray, *, robust: bool = True,
                           threshold: float | None = None, rng: np.random.Generator | None = None,
                           refine: bool = True, confidence: float = 0.999,
                           max_iterations: int = 10_000) -> dict:
    """Full two-view pipeline on normalised coordinates.

    1. hypothesis: rank-2 8-point (RANSAC if ``robust``, else all points);
    2. projection onto the essential manifold and cheirality-based decomposition;
    3. optional non-linear refinement on the inliers (Sampson error);
    4. inliers re-classified with the final essential matrix.

    Returns ``dict(R, t (unit), inliers, num_iterations)``.
    """
    n = xn1.shape[0]
    if robust:
        if threshold is None or rng is None:
            raise ValueError("robust estimation needs a threshold and an rng")
        rr = essential_ransac(xn1, xn2, threshold, rng, confidence, max_iterations)
        if rr.model is None:
            return {"R": None, "t": None, "inliers": np.zeros(n, bool), "num_iterations": rr.num_iterations}
        E0, inl, iters = rr.model, rr.inliers, rr.num_iterations
    else:
        E0, inl, iters = essential_8point(xn1, xn2, enforce=False), np.ones(n, bool), 0
        if E0 is None:
            return {"R": None, "t": None, "inliers": np.zeros(n, bool), "num_iterations": 0}
    R, t, _ = recover_pose(project_to_essential(E0), xn1[inl], xn2[inl])
    if refine:
        R, t, _ = refine_relative_pose(R, t, xn1[inl], xn2[inl])
    if robust:
        inl = sampson_distance(hat(t) @ R, xn1, xn2) <= threshold
    return {"R": R, "t": t, "inliers": inl, "num_iterations": iters}
