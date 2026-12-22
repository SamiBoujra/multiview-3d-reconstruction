"""Image -> tensor conversion and padding for stereo networks.

Conventions (shared with :mod:`mv3d.stereo`): images are rectified, rows correspond, and
the disparity of a left pixel is ``d = u_L - u_R >= 0``. Networks receive the images as
float tensors in grey levels ``[0, 255]``, ``(N, 3, H, W)``; a single-channel image is
replicated to three channels (the classical methods see the same grey image).

Padding: replicate-padding to a multiple of ``divis_by`` (32 for RAFT-Stereo's
evaluation code), split evenly left/right and top/bottom like the reference
``InputPadder(mode='sintel')``. Because both images are padded by the same columns,
disparities are unchanged; :meth:`Padder.unpad` crops the prediction back.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def to_tensor(img: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """``(H, W)`` or ``(H, W, 3)`` uint8/float image -> ``(1, 3, H, W)`` float32 in [0, 255]."""
    a = np.asarray(img, np.float32)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected (H, W) or (H, W, 3), got {a.shape}")
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].to(device)


class Padder:
    def __init__(self, shape, divis_by: int = 32):
        h, w = shape[-2:]
        ph = (-h) % divis_by
        pw = (-w) % divis_by
        self.pad = [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2]  # left, right, top, bottom
        self.h, self.w = h, w

    def __call__(self, *xs: torch.Tensor) -> list[torch.Tensor]:
        return [F.pad(x, self.pad, mode="replicate") for x in xs]

    def unpad(self, x: torch.Tensor) -> torch.Tensor:
        t, l = self.pad[2], self.pad[0]
        return x[..., t:t + self.h, l:l + self.w]


def disparity_to_depth(d: np.ndarray, focal_px: float, baseline_m: float, doffs_px: float = 0.0) -> np.ndarray:
    """``Z = f B / (d - doffs)``; NaN where ``d - doffs <= 0`` or ``d`` is NaN."""
    dd = np.asarray(d, np.float64) - doffs_px
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dd > 0, focal_px * baseline_m / dd, np.nan)


def depth_to_disparity(z: np.ndarray, focal_px: float, baseline_m: float, doffs_px: float = 0.0) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return focal_px * baseline_m / np.asarray(z, np.float64) + doffs_px
