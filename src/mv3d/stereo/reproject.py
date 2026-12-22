"""Depth from a rectified left image back in the original (unrectified) view.

The rectified left camera and the original camera share their centre and differ by a
rotation (:mod:`mv3d.stereo.rectify`). For an original pixel ``p`` the rectified pixel is
``q = H_left p`` (homogeneous); the rectified depth ``Z_r(q)`` gives the point
``X_r = Z_r K_r^-1 q`` in the rectified camera frame and

    X_o = R_o R_r^T X_r,        Z_o = e_3^T X_o

in the original camera frame (``R_o``, ``R_r`` world-to-camera rotations). ``1 / Z_r`` is
interpolated bilinearly when the four surrounding rectified pixels all have depths within
``rel_tol`` (1 %) of each other - inverse depth is an affine function of the pixel
coordinates on a plane, so this is exact on planar surfaces - and ``Z_r`` is taken from
the nearest pixel otherwise, so no depth is interpolated across a discontinuity; pixels
mapping outside the rectified image, or onto a missing estimate, get NaN.
"""

from __future__ import annotations

import numpy as np

from mv3d.camera.pinhole import PinholeCamera
from mv3d.stereo.rectify import RectifiedPair


def rectified_depth_to_view(pair: RectifiedPair, depth_rect: np.ndarray, cam: PinholeCamera,
                            rel_tol: float = 0.01) -> np.ndarray:
    """Depth map of ``cam`` (the original camera of ``pair.left``) from the rectified left depth."""
    if pair.swapped:
        raise ValueError("cam must be the left camera of the pair (pair.swapped is True)")
    if not np.allclose(cam.center, pair.left.center, atol=1e-9):
        raise ValueError("cam and pair.left do not share their centre")
    K = cam.intrinsics
    H, W = K.height, K.width
    vv, uu = np.mgrid[0:H, 0:W]
    p = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3).astype(np.float64)
    q = p @ pair.H_left.T
    q = q[:, :2] / q[:, 2:]
    Kr = pair.left.intrinsics
    Dr = np.asarray(depth_rect, np.float64)
    qi = np.rint(q).astype(np.int64)
    inside = (qi[:, 0] >= 0) & (qi[:, 0] < Kr.width) & (qi[:, 1] >= 0) & (qi[:, 1] < Kr.height)
    z = np.full(len(p), np.nan)
    z[inside] = Dr[qi[inside, 1], qi[inside, 0]]
    # bilinear where the 4 neighbours exist and agree
    x0 = np.floor(q[:, 0]).astype(np.int64)
    y0 = np.floor(q[:, 1]).astype(np.int64)
    in4 = (x0 >= 0) & (x0 + 1 < Kr.width) & (y0 >= 0) & (y0 + 1 < Kr.height)
    idx = np.flatnonzero(in4)
    if idx.size:
        xa, ya = x0[idx], y0[idx]
        z00, z10 = Dr[ya, xa], Dr[ya, xa + 1]
        z01, z11 = Dr[ya + 1, xa], Dr[ya + 1, xa + 1]
        st = np.stack([z00, z10, z01, z11])
        with np.errstate(invalid="ignore"):
            agree = np.all(np.isfinite(st), 0) & (st.max(0) <= st.min(0) * (1 + rel_tol))
        fx = q[idx, 0] - xa
        fy = q[idx, 1] - ya
        with np.errstate(divide="ignore", invalid="ignore"):
            ib = (1 / z00 * (1 - fx) + 1 / z10 * fx) * (1 - fy) + (1 / z01 * (1 - fx) + 1 / z11 * fx) * fy
            z[idx[agree]] = 1.0 / ib[agree]
    ok = np.isfinite(z) & (z > 0)
    out = np.full(len(p), np.nan)
    if ok.any():
        qh = np.column_stack([q[ok], np.ones(ok.sum())])
        Xr = (qh @ Kr.K_inv.T) * z[ok, None]
        Xo = Xr @ (cam.R_cw @ pair.left.R_cw.T).T
        out[ok] = Xo[:, 2]
    return out.reshape(H, W)
