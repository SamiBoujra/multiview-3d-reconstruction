"""Camera pose from 2D-3D correspondences (Perspective-n-Point).

* :func:`pnp_dlt` - linear 12-parameter DLT on normalised image coordinates
  (needs N >= 6 points, not all coplanar), with Hartley/3D normalisation; the
  3x3 block is projected onto SO(3) and the scale recovered from its singular values.
* :func:`refine_pose` - Levenberg-Marquardt on the pixel reprojection error using
  the analytic pose Jacobian and the left perturbation of
  :func:`mv3d.geometry.transforms.pose_retract`.
* :func:`solve_pnp` = DLT + refinement; :func:`solve_pnp_ransac` wraps it in RANSAC.
"""

from __future__ import annotations

import numpy as np

from mv3d.camera.pinhole import PinholeCamera
from mv3d.geometry.epipolar import hartley_normalization
from mv3d.geometry.ransac import RansacResult, ransac
from mv3d.geometry.transforms import pose_retract


def _normalize_3d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = X.mean(axis=0)
    d = np.linalg.norm(X - c, axis=1).mean()
    s = np.sqrt(3.0) / d if d > 0 else 1.0
    T = np.eye(4)
    T[:3, :3] *= s
    T[:3, 3] = -s * c
    return (X - c) * s, T


def pnp_dlt(X_w: np.ndarray, xn: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Linear pose ``(R_cw, t_cw)`` from world points and normalised image coordinates."""
    n = X_w.shape[0]
    if n < 6:
        return None
    Xn, T3 = _normalize_3d(X_w)
    xs, T2 = hartley_normalization(xn)
    Xh = np.concatenate([Xn, np.ones((n, 1))], axis=1)
    A = np.zeros((2 * n, 12))
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -xs[:, :1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -xs[:, 1:2] * Xh
    _, _, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])  # thin SVD when A is tall
    P = np.linalg.inv(T2) @ Vt[-1].reshape(3, 4) @ T3
    # Fix the sign so that the points have positive depth.
    depth = (np.concatenate([X_w, np.ones((n, 1))], axis=1) @ P[2])
    if np.median(depth) < 0:
        P = -P
    M = P[:, :3]
    U, s, Vt3 = np.linalg.svd(M)
    R = U @ Vt3
    if np.linalg.det(R) < 0:  # degenerate / noisy configuration
        return None
    t = P[:, 3] / s.mean()
    return R, t


def refine_pose(camera: PinholeCamera, R_cw: np.ndarray, t_cw: np.ndarray, X_w: np.ndarray, uv: np.ndarray,
                max_iter: int = 30, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, float]:
    """LM refinement of a pose; intrinsics/distortion of ``camera`` are held fixed.

    Returns ``(R, t, rms_px)``. Points behind the camera are excluded from each
    iteration's cost (they have no defined projection).
    """
    cam = camera.with_pose(R_cw, t_cw)
    lam = 1e-3

    def evaluate(c):
        z = c.world_to_camera(X_w)[:, 2]
        m = z > 0
        if m.sum() < 3:
            return np.inf, None, None, m
        pj = c.project_with_jacobians(X_w[m])
        r = (pj.uv - uv[m]).reshape(-1)
        return float(r @ r), r, pj.d_pose.reshape(-1, 6), m

    cost, r, J, m = evaluate(cam)
    if J is None:
        return R_cw, t_cw, np.inf
    for _ in range(max_iter):
        H = J.T @ J
        g = J.T @ r
        delta = -np.linalg.solve(H + lam * np.trace(H) / 6.0 * np.eye(6), g)
        R_new, t_new = pose_retract(cam.R_cw, cam.t_cw, delta)
        cand = cam.with_pose(R_new, t_new)
        c_new, r_new, J_new, m_new = evaluate(cand)
        if c_new <= cost and m_new.sum() >= m.sum():
            cam, cost, r, J, m = cand, c_new, r_new, J_new, m_new
            lam *= 0.3
            if np.linalg.norm(delta) < tol * (1.0 + np.linalg.norm(cam.t_cw)):
                break
        else:
            lam *= 10.0
            if lam > 1e10:
                break
    return cam.R_cw, cam.t_cw, float(np.sqrt(cost / (2 * m.sum())))


def solve_pnp(camera: PinholeCamera, X_w: np.ndarray, uv: np.ndarray,
              refine: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """Pose of ``camera`` (its intrinsics/distortion are used; its pose is ignored)."""
    xn, _ = camera.normalized(uv)
    est = pnp_dlt(X_w, xn)
    if est is None or not refine:
        return est
    R, t, _ = refine_pose(camera, est[0], est[1], X_w, uv)
    return R, t


def reprojection_errors(camera: PinholeCamera, R_cw, t_cw, X_w, uv) -> np.ndarray:
    """Per-point pixel error; ``inf`` for points behind the camera."""
    p = camera.with_pose(R_cw, t_cw).project(X_w)
    e = np.linalg.norm(p.uv - uv, axis=1)
    e[~p.in_front] = np.inf
    return e


def solve_pnp_ransac(camera: PinholeCamera, X_w: np.ndarray, uv: np.ndarray, threshold_px: float,
                     rng: np.random.Generator, confidence: float = 0.999, max_iterations: int = 10_000,
                     refine: bool = True) -> RansacResult:
    """RANSAC over 6-point DLT samples, then LM refinement on the final inlier set.

    ``result.model`` is ``(R_cw, t_cw)`` or ``None``.
    """
    xn, _ = camera.normalized(uv)
    res = ransac(X_w.shape[0], 6, lambda idx: pnp_dlt(X_w[idx], xn[idx]),
                 lambda m: reprojection_errors(camera, m[0], m[1], X_w, uv),
                 threshold_px, rng, confidence=confidence, max_iterations=max_iterations)
    if res.model is not None and refine and res.num_inliers >= 6:
        i = res.inliers
        R, t, _ = refine_pose(camera, res.model[0], res.model[1], X_w[i], uv[i])
        res.model = (R, t)
        res.inliers = reprojection_errors(camera, R, t, X_w, uv) <= threshold_px
        res.num_inliers = int(res.inliers.sum())
    return res


def solve_pnp_ransac_cv2(camera: PinholeCamera, X_w: np.ndarray, uv: np.ndarray, threshold_px: float,
                         rng: np.random.Generator, confidence: float = 0.999, max_iterations: int = 10_000,
                         refine: bool = True) -> RansacResult:
    """OpenCV P3P-RANSAC as the hypothesis generator, then the same LM refinement and
    inlier classification as :func:`solve_pnp_ransac` (only the sampling stage differs).

    Distortion-free cameras only (OpenCV receives ``K`` and no distortion coefficients).
    ``cv2.setRNGSeed`` is called with a value drawn from ``rng`` for reproducibility.
    """
    import cv2

    if camera.distortion is not None:
        raise ValueError("solve_pnp_ransac_cv2 supports distortion-free cameras only")
    n = X_w.shape[0]
    fail = RansacResult(None, np.zeros(n, bool), 0, 0)
    if n < 4:
        return fail
    cv2.setRNGSeed(int(rng.integers(2**31 - 1)))
    ok, rvec, tvec, inl = cv2.solvePnPRansac(X_w.astype(np.float64), uv.astype(np.float64), camera.intrinsics.K,
                                             None, iterationsCount=int(max_iterations),
                                             reprojectionError=float(threshold_px), confidence=float(confidence),
                                             flags=cv2.SOLVEPNP_P3P)
    if not ok or inl is None or len(inl) < 4:
        return fail
    R = cv2.Rodrigues(rvec)[0]
    t = tvec.ravel()
    mask = np.zeros(n, bool)
    mask[inl.ravel()] = True
    if refine and mask.sum() >= 6:
        R, t, _ = refine_pose(camera, R, t, X_w[mask], uv[mask])
    mask = reprojection_errors(camera, R, t, X_w, uv) <= threshold_px
    return RansacResult((R, t), mask, -1, int(mask.sum()))
