"""Independent reference bundle adjuster built on ``scipy.optimize.least_squares``.

It shares nothing with :mod:`mv3d.optimization.bundle_adjustment` except the camera
projection: a different parametrisation (absolute rotation vectors via SciPy's
``Rotation``), numerical Jacobians (finite differences with a sparsity pattern), and
SciPy's trust-region-reflective solver. It is used only to validate our solver:
the two must reach the same cost (the cost is invariant to the gauge, which this
reference leaves free apart from the fixed cameras).
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from mv3d.camera.pinhole import PinholeCamera


def scipy_bundle_adjust(cameras: Sequence[PinholeCamera], points: np.ndarray, cam_idx: np.ndarray,
                        pt_idx: np.ndarray, uv: np.ndarray, fixed_cameras: Sequence[int] = (0,),
                        ftol: float = 1e-12, xtol: float = 1e-12, gtol: float = 1e-12,
                        max_nfev: int | None = None) -> dict:
    """Squared-loss BA. Returns ``dict(cameras, points, cost, nfev, time_s, status)``.

    ``cost`` is ``sum |r|^2`` (SciPy's own cost is half of it).
    """
    t0 = time.perf_counter()
    C, N = len(cameras), points.shape[0]
    free = [c for c in range(C) if c not in set(fixed_cameras)]
    col = {c: i for i, c in enumerate(free)}
    nc = 6 * len(free)
    x0 = np.concatenate([np.concatenate([Rotation.from_matrix(cameras[c].R_cw).as_rotvec(), cameras[c].t_cw])
                         for c in free] + [points.ravel()])
    cam_idx = np.asarray(cam_idx)
    pt_idx = np.asarray(pt_idx)

    def unpack(x):
        cams = list(cameras)
        for c in free:
            p = x[6 * col[c]:6 * col[c] + 6]
            cams[c] = cameras[c].with_pose(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:].copy())
        return cams, x[nc:].reshape(N, 3)

    def fun(x):
        cams, X = unpack(x)
        r = np.empty((cam_idx.size, 2))
        for c in range(C):
            m = cam_idx == c
            if m.any():
                X_c = cams[c].world_to_camera(X[pt_idx[m]])
                xn = X_c[:, :2] / X_c[:, 2:3]
                r[m] = cams[c].intrinsics.normalized_to_pixel(cams[c]._distort(xn)) - uv[m]
        return r.ravel()

    A = lil_matrix((2 * cam_idx.size, x0.size), dtype=int)
    rows = np.arange(cam_idx.size)
    for k in range(2):
        for c in free:
            m = rows[cam_idx == c]
            for j in range(6):
                A[2 * m + k, 6 * col[c] + j] = 1
        for j in range(3):
            A[2 * rows + k, nc + 3 * pt_idx + j] = 1
    res = least_squares(fun, x0, jac_sparsity=A, method="trf", x_scale="jac", ftol=ftol, xtol=xtol,
                        gtol=gtol, max_nfev=max_nfev)
    cams, X = unpack(res.x)
    return {"cameras": cams, "points": X.copy(), "cost": float(2.0 * res.cost), "nfev": int(res.nfev),
            "time_s": time.perf_counter() - t0, "status": int(res.status)}
