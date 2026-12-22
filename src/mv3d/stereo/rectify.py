"""Rectification of a calibrated image pair (Fusiello, Trucco & Verri, MVA 2000).

Both rectified cameras keep their centres and share one rotation ``R``:

* ``x`` axis along the baseline ``c_right - c_left``,
* ``y = z_mean x x`` with ``z_mean`` the mean optical axis of the two cameras,
* ``z = x x y``.

They also share ``f`` and ``c_y``, so a scene point has the same row in both
images. Each image keeps its own ``c_x`` so that it stays centred, as in the
Middlebury 2014 convention; the disparity is then

    d = u_left - u_right = f B / Z + doffs,      doffs = c_x,left - c_x,right.

The left camera is the one that sees the other on its +x side (``swapped`` says
whether that is the second input). Otherwise the rectified images would be
turned by 180 degrees.

Pixel mapping, original -> rectified: ``H = K_rect R R_orig^T K_orig^-1``
(a pure rotation about the camera centre, so no depth is needed). Images are
resampled with the inverse maps and bilinear interpolation. Lens distortion is
not supported (this package's rendered scenes have none).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mv3d.camera.pinhole import Intrinsics, PinholeCamera


@dataclass(frozen=True)
class RectifiedPair:
    left: PinholeCamera  # rectified cameras (same R, f, c_y)
    right: PinholeCamera
    baseline: float  # |c_right - c_left|, world units
    doffs: float  # c_x,left - c_x,right [px]
    swapped: bool  # True: left = second input camera
    H_left: np.ndarray  # original -> rectified pixel homographies (3x3)
    H_right: np.ndarray

    @property
    def focal(self) -> float:
        return self.left.intrinsics.fx

    def depth_to_disparity(self, depth: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return self.focal * self.baseline / np.asarray(depth, float) + self.doffs

    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = self.focal * self.baseline / (np.asarray(disparity, float) - self.doffs)
        return np.where(z > 0, z, np.nan)


def _corners(K: Intrinsics) -> np.ndarray:
    w, h = K.width - 1, K.height - 1
    return np.array([[0, 0], [w / 2, 0], [w, 0], [w, h / 2], [w, h], [w / 2, h], [0, h], [0, h / 2]], float)


def _apply_h(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    p = np.column_stack([uv, np.ones(len(uv))]) @ H.T
    return p[:, :2] / p[:, 2:]


def rectify_pair(cam_a: PinholeCamera, cam_b: PinholeCamera, focal: float | None = None,
                 size: tuple[int, int] | None = None) -> RectifiedPair:
    """Rectifying cameras for ``cam_a``/``cam_b``.

    ``focal`` defaults to ``cam_a``'s ``fx``; ``size = (width, height)`` defaults to
    ``cam_a``'s image size.
    """
    if cam_a.distortion is not None or cam_b.distortion is not None:
        raise ValueError("rectify_pair supports distortion-free cameras only")
    c_a, c_b = cam_a.center, cam_b.center
    base = c_b - c_a
    B = float(np.linalg.norm(base))
    if B <= 0:
        raise ValueError("cameras share their centre: no baseline")
    swapped = bool(base @ cam_a.R_cw[0] < 0)
    left, right = (cam_b, cam_a) if swapped else (cam_a, cam_b)
    x = (right.center - left.center) / B
    z_mean = left.R_cw[2] + right.R_cw[2]
    y = np.cross(z_mean, x)
    if np.linalg.norm(y) < 1e-9:
        raise ValueError("baseline parallel to the viewing direction: rectification undefined")
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    R = np.vstack([x, y, z])
    f = float(focal if focal is not None else cam_a.intrinsics.fx)
    W, Hh = size if size is not None else (cam_a.intrinsics.width, cam_a.intrinsics.height)
    # rectified positions with c = 0, used to centre each image
    K0 = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])
    H0 = [K0 @ R @ c.R_cw.T @ c.intrinsics.K_inv for c in (left, right)]
    pts = [_apply_h(H, _corners(c.intrinsics)) for H, c in zip(H0, (left, right))]
    cx = [(W - 1) / 2 - 0.5 * (p[:, 0].min() + p[:, 0].max()) for p in pts]
    allv = np.concatenate([p[:, 1] for p in pts])
    cy = (Hh - 1) / 2 - 0.5 * (allv.min() + allv.max())
    cams, Hs = [], []
    for c, cxi in zip((left, right), cx):
        Kr = Intrinsics(f, f, float(cxi), float(cy), int(W), int(Hh))
        cams.append(PinholeCamera(Kr, R.copy(), -R @ c.center))
        Hs.append(Kr.K @ R @ c.R_cw.T @ c.intrinsics.K_inv)
    return RectifiedPair(cams[0], cams[1], B, float(cx[0] - cx[1]), swapped, Hs[0], Hs[1])


def _remap(img: np.ndarray, H: np.ndarray, K_out: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    W, Hh = K_out.width, K_out.height
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(Hh, dtype=np.float64))
    src = np.stack([uu, vv, np.ones_like(uu)], -1) @ np.linalg.inv(H).T
    mx = (src[..., 0] / src[..., 2]).astype(np.float32)
    my = (src[..., 1] / src[..., 2]).astype(np.float32)
    out = cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0)
    h, w = img.shape[:2]
    valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return out, valid


def rectify_images(pair: RectifiedPair, img_a: np.ndarray, img_b: np.ndarray):
    """Resample the two input images: ``(left, right, valid_left, valid_right)`` (float32).

    ``img_a``/``img_b`` are in the order given to :func:`rectify_pair`; the outputs are
    in left/right order.
    """
    il, ir = (img_b, img_a) if pair.swapped else (img_a, img_b)
    left, vl = _remap(il, pair.H_left, pair.left.intrinsics)
    right, vr = _remap(ir, pair.H_right, pair.right.intrinsics)
    return left, right, vl, vr
