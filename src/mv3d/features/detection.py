"""Keypoint detection and description (OpenCV SIFT / ORB) in the project's conventions.

Keypoint positions are returned as ``(N, 2)`` float64 pixel coordinates ``(u, v)`` in
this project's convention (zero-based pixel centres).

Measured (Phase 3, OpenCV 5.1.0): SIFT keypoints on analytic Gaussian blobs at known
sub-pixel centres are offset by **+0.25 px in both u and v** (std 0.01-0.02 px, the
same in octaves -1, 0 and 1). ``SIFT_OFFSET_PX`` is therefore subtracted from SIFT
positions by default (``correct_offset=True``). ORB keypoints are not refined to
sub-pixel precision and are returned unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

METHODS = ("sift", "orb")
SIFT_OFFSET_PX = 0.25


@dataclass
class Features:
    uv: np.ndarray  # (N, 2) float64
    size: np.ndarray  # (N,) keypoint diameter in pixels (OpenCV ``size``)
    angle: np.ndarray  # (N,) degrees
    response: np.ndarray  # (N,)
    octave: np.ndarray  # (N,) OpenCV-packed octave
    descriptors: np.ndarray  # (N, D) float32 (SIFT) or uint8 (ORB)
    method: str

    def __len__(self) -> int:
        return int(self.uv.shape[0])

    @property
    def norm(self) -> int:
        return cv2.NORM_HAMMING if self.method == "orb" else cv2.NORM_L2  # binary only for ORB


def detect(image: np.ndarray, method: str = "sift", max_features: int = 4000, correct_offset: bool = True,
           contrast_threshold: float = 0.04) -> Features:
    """Detect and describe keypoints in a grey-level uint8 image.

    ``contrast_threshold`` is SIFT's (OpenCV default 0.04); ignored for ORB.
    """
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=contrast_threshold)
    elif method == "orb":
        det = cv2.ORB_create(nfeatures=max_features)
    else:
        raise ValueError(f"unknown feature method {method!r}; expected one of {METHODS}")
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("expected a 2D uint8 image")
    kps, desc = det.detectAndCompute(image, None)
    n = len(kps)
    if desc is None:
        desc = np.zeros((0, 128 if method == "sift" else 32), np.float32 if method == "sift" else np.uint8)
    uv = np.array([k.pt for k in kps], np.float64).reshape(n, 2)
    if method == "sift" and correct_offset:
        uv -= SIFT_OFFSET_PX
    return Features(
        uv=uv,
        size=np.array([k.size for k in kps], np.float64),
        angle=np.array([k.angle for k in kps], np.float64),
        response=np.array([k.response for k in kps], np.float64),
        octave=np.array([k.octave for k in kps], np.int64),
        descriptors=desc,
        method=method,
    )
