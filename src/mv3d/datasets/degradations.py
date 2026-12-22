"""Controlled image degradations for stereo robustness studies (NumPy / OpenCV, no PyTorch).

All functions take and return ``uint8`` grey images ``(L, R)`` of a rectified pair and
leave the ground truth unchanged; units are physical or sensor units:

* ``noise``: additive Gaussian noise, standard deviation in grey levels (both images);
* ``motion_blur``: horizontal box kernel of the given length in pixels (both images;
  horizontal = along the epipolar lines, the direction that matters for matching);
* ``defocus``: pillbox (disk) kernel of the given radius in pixels (both images);
* ``exposure``: right image multiplied by a gain (``1`` = unchanged), clipped;
* ``jpeg``: JPEG compression at the given quality (``100`` = none applied);
* ``vertical_shift``: the right image moved down by the given amount in pixels
  (bilinear) - a rectification error that breaks the equal-row assumption;
* ``yaw_error``: the right camera rotated about its y axis by the given angle in degrees
  (homography ``K R_y K^-1`` applied to the right image) - a calibration error that,
  to first order, adds ``f tan(angle)`` pixels to every disparity.
"""

from __future__ import annotations

import cv2
import numpy as np

KINDS = ("noise", "motion_blur", "defocus", "exposure", "jpeg", "vertical_shift", "yaw_error")


def _u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def apply(L: np.ndarray, R: np.ndarray, kind: str, level: float, rng: np.random.Generator,
          focal_px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    level = float(level)
    if kind == "noise":
        if level <= 0:
            return L, R
        return (_u8(L + rng.normal(0, level, L.shape)), _u8(R + rng.normal(0, level, R.shape)))
    if kind == "motion_blur":
        n = int(round(level))
        if n <= 1:
            return L, R
        k = np.ones((1, n), np.float32) / n
        return _u8(cv2.filter2D(L.astype(np.float32), -1, k)), _u8(cv2.filter2D(R.astype(np.float32), -1, k))
    if kind == "defocus":
        if level <= 0:
            return L, R
        r = int(np.ceil(level))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        k = (xx ** 2 + yy ** 2 <= level ** 2).astype(np.float32)
        k /= k.sum()
        return _u8(cv2.filter2D(L.astype(np.float32), -1, k)), _u8(cv2.filter2D(R.astype(np.float32), -1, k))
    if kind == "exposure":
        return L, _u8(R.astype(np.float32) * level)
    if kind == "jpeg":
        if level >= 100:
            return L, R
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(level)]
        return (cv2.imdecode(cv2.imencode(".jpg", L, q)[1], cv2.IMREAD_GRAYSCALE),
                cv2.imdecode(cv2.imencode(".jpg", R, q)[1], cv2.IMREAD_GRAYSCALE))
    if kind == "vertical_shift":
        if level == 0:
            return L, R
        M = np.float32([[1, 0, 0], [0, 1, level]])
        return L, cv2.warpAffine(R, M, (R.shape[1], R.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    if kind == "yaw_error":
        if level == 0:
            return L, R
        if focal_px is None:
            raise ValueError("yaw_error needs focal_px")
        h, w = R.shape
        K = np.array([[focal_px, 0, (w - 1) / 2], [0, focal_px, (h - 1) / 2], [0, 0, 1]])
        a = np.radians(level)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        H = K @ Ry @ np.linalg.inv(K)
        return L, cv2.warpPerspective(R, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    raise ValueError(f"unknown degradation {kind!r}; expected one of {KINDS}")
