"""Sparse bundle adjustment: Levenberg-Marquardt with a Schur complement on the points.

Problem. Cameras ``c`` with world-to-camera poses ``(R_c, t_c)`` and points ``X_p``
are refined to minimise the (optionally robust) pixel reprojection cost::

    cost = sum_m rho(|pi_c(X_p) - uv_m|^2)          (m = observation of point p in camera c)

with ``rho(s) = s`` (squared), Huber or Cauchy (scale ``delta`` in pixels). Robust losses
are handled by iteratively reweighted least squares: each observation's residual and
Jacobian are scaled by ``sqrt(rho'(s))`` (the first-order "Triggs" approximation),
while step acceptance always uses the true robust cost.

Parametrisation. Each pose is updated on the left in the camera frame, exactly as in
:func:`mv3d.geometry.transforms.pose_retract` (rotation first). Optionally the
intrinsics ``(fx, fy, cx, cy)`` shared by all cameras are refined as one extra block.

Gauge. A reconstruction from images alone is defined up to a similarity (7 DOF). The
caller fixes it by holding some cameras constant (``fixed_cameras``, 6 DOF each) and,
for monocular problems, fixing the scale by constraining one more camera
(``scale_camera``): its translation may only move orthogonally to ``t_c``, and ``|t_c|``
is restored after each step, so ``|t_c|`` is exactly constant.

Linear algebra. Normal equations ``[[U, W], [W^T, V]] [dc; dp] = -[g_c; g_p]`` are
reduced to the camera system ``S dc = -(g_c - W V^-1 g_p)`` with ``S = U - W V^-1 W^T``
(``V`` is block-diagonal with 3x3 blocks, one per point). ``S`` is dense of size
``6 C (+4)``, i.e. a *dense Schur* solver: ideal for tens of cameras, not thousands.
It is assembled block-wise: only pairs of observations of the same point contribute
(``sum_p k_p^2`` 6x6 or 10x10 blocks for track lengths ``k_p``), scattered with
``np.bincount``; nothing of size ``M x 6C`` is formed.
Damping is Marquardt-style, ``lambda * diag(H)``, and lambda follows Nielsen's
gain-ratio rule.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.geometry.transforms import pose_retract

LOSSES = ("squared", "huber", "cauchy")


# ------------------------------------------------------------------------ robust losses
def robust_rho(s: np.ndarray, loss: str, delta: float) -> np.ndarray:
    """rho(s) for squared residual norms ``s`` (pixels^2). rho(s) ~= s for small s."""
    if loss == "squared":
        return s
    d2 = delta * delta
    if loss == "huber":
        r = np.sqrt(s)
        return np.where(r <= delta, s, 2.0 * delta * r - d2)
    if loss == "cauchy":
        return d2 * np.log1p(s / d2)
    raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES}")


def robust_weight(s: np.ndarray, loss: str, delta: float) -> np.ndarray:
    """rho'(s): IRLS weight of each observation."""
    if loss == "squared":
        return np.ones_like(s)
    if loss == "huber":
        r = np.sqrt(s)
        with np.errstate(divide="ignore"):
            return np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-300))
    if loss == "cauchy":
        return 1.0 / (1.0 + s / (delta * delta))
    raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES}")


# ------------------------------------------------------------------------------ result
@dataclass
class BAResult:
    cameras: list[PinholeCamera]
    points: np.ndarray
    initial_cost: float
    final_cost: float
    initial_rms_px: float  # un-weighted reprojection RMS per coordinate
    final_rms_px: float
    iterations: int
    num_accepted: int
    stop_reason: str
    time_s: float
    history: list[float] = field(default_factory=list)  # robust cost after each accepted step


# ------------------------------------------------------------------------------ solver
class _Problem:
    def __init__(self, cameras, points, cam_idx, pt_idx, uv, refine_intrinsics):
        self.C = len(cameras)
        self.N = points.shape[0]
        self.cam_idx = np.asarray(cam_idx, np.int64)
        self.pt_idx = np.asarray(pt_idx, np.int64)
        self.uv = np.asarray(uv, float)
        self.M = self.cam_idx.size
        self.refine_intrinsics = refine_intrinsics
        self.D = 6 * self.C + (4 if refine_intrinsics else 0)
        self.obs_of_cam = [np.flatnonzero(self.cam_idx == c) for c in range(self.C)]

    def evaluate(self, cams: Sequence[PinholeCamera], X: np.ndarray, jac: bool):
        """Residuals (M,2); with ``jac`` also d/dpose (M,2,6), d/dpoint (M,2,3), d/dK (M,2,4).

        Returns ``None`` if any observed point is at non-positive depth.
        """
        r = np.empty((self.M, 2))
        Jc = np.empty((self.M, 2, 6)) if jac else None
        Jp = np.empty((self.M, 2, 3)) if jac else None
        Jk = np.empty((self.M, 2, 4)) if jac and self.refine_intrinsics else None
        for c, m in enumerate(self.obs_of_cam):
            if m.size == 0:
                continue
            Xm = X[self.pt_idx[m]]
            if jac:
                if np.any(cams[c].world_to_camera(Xm)[:, 2] <= 0):
                    return None
                pj = cams[c].project_with_jacobians(Xm)
                r[m] = pj.uv - self.uv[m]
                Jc[m], Jp[m] = pj.d_pose, pj.d_point
                if Jk is not None:
                    Jk[m] = pj.d_intrinsics
            else:
                p = cams[c].project(Xm)
                if not np.all(p.in_front):
                    return None
                r[m] = p.uv - self.uv[m]
        return r, Jc, Jp, Jk


def _intrinsics_shared(cameras: Sequence[PinholeCamera]) -> bool:
    k0 = cameras[0].intrinsics
    return all(c.intrinsics == k0 for c in cameras)


def bundle_adjust(cameras: Sequence[PinholeCamera], points: np.ndarray, cam_idx: np.ndarray,
                  pt_idx: np.ndarray, uv: np.ndarray, *, fixed_cameras: Sequence[int] = (0,),
                  scale_camera: int | None = None, refine_intrinsics: bool = False,
                  loss: str = "squared", loss_scale_px: float = 1.0, max_iter: int = 100,
                  ftol: float = 1e-10, xtol: float = 1e-12, lambda0: float = 1e-4) -> BAResult:
    """Refine cameras and points (see module docstring). Inputs are not modified.

    ``cam_idx``/``pt_idx`` index into ``cameras``/``points``; every point must be observed
    at least once and every observed point must start in front of its cameras.
    Returns new cameras/points; ``stop_reason`` is one of ``ftol``, ``xtol``,
    ``max_iter``, ``lambda`` (no further decrease possible).
    """
    if loss not in LOSSES:
        raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES}")
    if refine_intrinsics and not _intrinsics_shared(cameras):
        raise ValueError("refine_intrinsics requires all cameras to share the same intrinsics")
    if refine_intrinsics and any(c.distortion is not None for c in cameras):
        raise ValueError("intrinsics refinement with distortion is not supported")
    t0 = time.perf_counter()
    cams = list(cameras)
    X = np.array(points, float, copy=True)
    prob = _Problem(cams, X, cam_idx, pt_idx, uv, refine_intrinsics)
    C, N, D = prob.C, prob.N, prob.D
    if np.bincount(prob.pt_idx, minlength=N).min(initial=1) == 0:
        raise ValueError("every point must have at least one observation")

    fixed = set(int(i) for i in fixed_cameras)
    if scale_camera is not None and int(scale_camera) in fixed:
        raise ValueError("scale_camera must not also be fixed")

    def projector(c: int, cam: PinholeCamera) -> np.ndarray:
        """6x6 orthogonal projector onto the camera's free pose directions."""
        if c in fixed:
            return np.zeros((6, 6))
        P = np.eye(6)
        if scale_camera is not None and c == int(scale_camera):
            n = np.linalg.norm(cam.t_cw)
            if n == 0:
                raise ValueError("scale_camera has zero translation; cannot fix scale with it")
            u = cam.t_cw / n
            P[3:, 3:] -= np.outer(u, u)
        return P

    def robust_cost(r):
        return float(robust_rho(np.sum(r * r, axis=1), loss, loss_scale_px).sum())

    ev = prob.evaluate(cams, X, jac=True)
    if ev is None:
        raise ValueError("an observed point is at non-positive depth in the initial estimate")
    r, Jc, Jp, Jk = ev
    cost = robust_cost(r)
    init_cost = cost
    init_rms = float(np.sqrt(np.mean(r * r)))
    lam, nu = lambda0, 2.0
    history: list[float] = []
    stop, it, accepted = "max_iter", 0, 0
    I3 = np.eye(3)

    # Structure (constant during the solve). Each observation touches the 6 pose
    # parameters of its camera and, optionally, the 4 shared intrinsics: ``cols`` lists
    # those columns of the reduced (camera) system. ``pa``/``pb`` enumerate all ordered
    # pairs of observations of the same point; the Schur complement only couples those.
    kdim = 4 if prob.refine_intrinsics else 0
    dd = 6 + kdim
    cols = 6 * prob.cam_idx[:, None] + np.arange(6)[None]
    if kdim:
        cols = np.concatenate([cols, np.broadcast_to(6 * C + np.arange(4), (prob.M, 4))], axis=1)
    order = np.argsort(prob.pt_idx, kind="stable")
    counts = np.bincount(prob.pt_idx, minlength=N)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    k_of = counts[prob.pt_idx[order]]  # group size of each sorted observation
    pa = np.repeat(order, k_of)
    first = np.repeat(starts[prob.pt_idx[order]], k_of)
    within = np.arange(pa.size) - np.repeat(np.cumsum(k_of) - k_of, k_of)
    pb = order[first + within]
    lin_pairs = (cols[pa][:, :, None] * D + cols[pb][:, None, :]).ravel()
    lin_self = (cols[:, :, None] * D + cols[:, None, :]).ravel()

    def scatter_DD(lin, vals):
        return np.bincount(lin, weights=vals.ravel(), minlength=D * D).reshape(D, D)

    for it in range(1, max_iter + 1):
        s = np.sum(r * r, axis=1)
        w = np.sqrt(robust_weight(s, loss, loss_scale_px))
        rw = r * w[:, None]
        projs = np.stack([projector(c, cams[c]) for c in range(C)])
        Jr = np.einsum("mki,mij->mkj", Jc, projs[prob.cam_idx])  # (M, 2, 6), gauge-projected
        if kdim:
            Jr = np.concatenate([Jr, Jk], axis=2)
        Jr = Jr * w[:, None, None]
        Jpw = Jp * w[:, None, None]

        U = scatter_DD(lin_self, np.einsum("mki,mkj->mij", Jr, Jr))
        g_c = np.bincount(cols.ravel(), weights=np.einsum("mki,mk->mi", Jr, rw).ravel(), minlength=D)
        Vb = np.zeros((N, 3, 3))
        np.add.at(Vb, prob.pt_idx, np.einsum("mki,mkj->mij", Jpw, Jpw))
        g_p = np.zeros((N, 3))
        np.add.at(g_p, prob.pt_idx, np.einsum("mki,mk->mi", Jpw, rw))
        Wm = np.einsum("mki,mkj->mij", Jr, Jpw)  # (M, dd, 3)
        # Fixed / gauge directions: unit curvature, zero gradient -> zero step.
        gauge = np.zeros((D, D))
        for c in range(C):
            gauge[6 * c:6 * c + 6, 6 * c:6 * c + 6] = np.eye(6) - projs[c]

        grad_norm = max(np.abs(g_c).max(initial=0.0), np.abs(g_p).max(initial=0.0))
        if grad_norm == 0.0:
            stop = "ftol"
            break

        while True:
            dU = lam * np.maximum(np.diag(U), 1e-12)
            dV = lam * np.maximum(np.diagonal(Vb, axis1=1, axis2=2), 1e-12)
            Ud = U + np.diag(dU) + gauge
            Vd = Vb + dV[:, :, None] * I3[None]
            Vinv = np.linalg.inv(Vd)
            Y = np.einsum("mdi,mij->mdj", Wm, Vinv[prob.pt_idx])  # W_m V_p^-1
            S = Ud - scatter_DD(lin_pairs, np.einsum("pdj,pej->pde", Y[pa], Wm[pb]))
            yg = np.einsum("mdj,mj->md", Y, g_p[prob.pt_idx])
            rhs = -(g_c - np.bincount(cols.ravel(), weights=yg.ravel(), minlength=D))
            try:
                dc = np.linalg.solve(S, rhs)
            except np.linalg.LinAlgError:
                dc = np.linalg.lstsq(S, rhs, rcond=None)[0]
            wdc = np.zeros((N, 3))
            np.add.at(wdc, prob.pt_idx, np.einsum("mdi,md->mi", Wm, dc[cols]))
            dp = -np.einsum("pij,pj->pi", Vinv, g_p + wdc)

            # Candidate state.
            cand_cams = []
            for c in range(C):
                if c in fixed:
                    cand_cams.append(cams[c])
                    continue
                delta = projs[c] @ dc[6 * c:6 * c + 6]
                Rn, tn = pose_retract(cams[c].R_cw, cams[c].t_cw, delta)
                if scale_camera is not None and c == int(scale_camera):
                    tn = tn * (np.linalg.norm(cams[c].t_cw) / np.linalg.norm(tn))
                cand_cams.append(cams[c].with_pose(Rn, tn))
            if Jk is not None:
                k = cams[0].intrinsics
                dk = dc[6 * C:]
                kn = Intrinsics(k.fx + dk[0], k.fy + dk[1], k.cx + dk[2], k.cy + dk[3], k.width, k.height)
                cand_cams = [PinholeCamera(kn, c_.R_cw, c_.t_cw, c_.distortion, c_.camera_id) for c_ in cand_cams]
            X_new = X + dp

            step_norm = np.sqrt(dc @ dc + np.sum(dp * dp))
            x_norm = np.sqrt(np.sum(X * X) + sum(np.sum(c_.t_cw**2) for c_ in cams))
            ev_new = prob.evaluate(cand_cams, X_new, jac=False)
            new_cost = robust_cost(ev_new[0]) if ev_new is not None else np.inf
            # Predicted decrease of the (weighted) linear model with Marquardt damping.
            pred = 0.5 * (dc @ (dU * dc) - dc @ g_c) \
                + 0.5 * (np.sum(dV * dp * dp) - np.sum(dp * g_p))
            pred *= 2.0  # cost is sum rho (not 1/2 sum rho)
            actual = cost - new_cost
            if np.isfinite(new_cost) and actual > 0 and pred > 0:
                rho_gain = actual / pred
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho_gain - 1.0) ** 3)
                nu = 2.0
                cams, X = cand_cams, X_new
                ev = prob.evaluate(cams, X, jac=True)
                r, Jc, Jp, Jk = ev
                rel = actual / max(cost, 1e-300)
                cost = new_cost
                history.append(cost)
                accepted += 1
                if rel < ftol:
                    stop = "ftol"
                elif step_norm < xtol * (x_norm + xtol):
                    stop = "xtol"
                else:
                    stop = ""
                break
            if step_norm < xtol * (x_norm + xtol):
                stop = "xtol"
                break
            lam *= nu
            nu *= 2.0
            if lam > 1e16:
                stop = "lambda"
                break
        if stop:
            break
    else:
        stop = "max_iter"

    return BAResult(cams, X, init_cost, cost, init_rms, float(np.sqrt(np.mean(r * r))), it, accepted,
                    stop, time.perf_counter() - t0, history)


def observation_arrays(mask: np.ndarray, uv: np.ndarray, cam_cols: Sequence[int] | None = None,
                       pt_rows: Sequence[int] | None = None):
    """Dense tracks -> sparse BA inputs.

    ``mask (N, V)`` and ``uv (N, V, 2)``; optional subsets of rows (points) and columns
    (cameras). Returns ``(cam_idx, pt_idx, uv_obs)`` with indices *into the subsets*.
    """
    rows = np.arange(mask.shape[0]) if pt_rows is None else np.asarray(pt_rows)
    cols = np.arange(mask.shape[1]) if cam_cols is None else np.asarray(cam_cols)
    sub = mask[np.ix_(rows, cols)]
    p, c = np.nonzero(sub)
    return c.astype(np.int64), p.astype(np.int64), uv[rows[p], cols[c]]
