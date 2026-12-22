"""Stereo augmentations that keep the ground truth exact (NumPy, before tensor conversion).

A sample is ``(left, right, disp, valid)`` with ``disp`` in pixels (``u_L - u_R``) and
``valid`` boolean. Geometric operations act on both images identically:

* crop: same window in both images - disparities unchanged;
* vertical flip: rows reversed in both images - disparities unchanged (a horizontal
  flip would swap the roles of the cameras and needs the right disparity map, so it is
  not used);
* scale by ``s``: both images resized by ``s``; disparity values multiply by ``s``.
  Disparity and mask are resampled with nearest neighbour, so no value is interpolated
  across a depth discontinuity, and a pixel stays valid only if its source pixel was.

Photometric operations (independently per image, so the network sees exposure
differences): gain, offset, gamma, Gaussian noise; values clipped to [0, 255].

The reference RAFT-Stereo training draws ``log2 s`` uniformly from ``spatial_scale``
(README fine-tuning command: ``--spatial_scale -0.2 0.4``) and jitters saturation; our
images are grey, so saturation jitter does not apply.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AugmentConfig:
    crop: tuple[int, int] = (320, 512)
    log2_scale: tuple[float, float] = (-0.2, 0.4)
    vflip_prob: float = 0.5
    gain: tuple[float, float] = (0.8, 1.2)
    offset: tuple[float, float] = (-10.0, 10.0)
    gamma: tuple[float, float] = (0.8, 1.25)
    noise_sigma: tuple[float, float] = (0.0, 3.0)
    photometric: bool = True


def scale(left, right, disp, valid, s: float):
    h, w = left.shape[:2]
    H, W = max(1, int(round(h * s))), max(1, int(round(w * s)))
    sx, sy = W / w, H / h
    L = cv2.resize(left, (W, H), interpolation=cv2.INTER_LINEAR)
    R = cv2.resize(right, (W, H), interpolation=cv2.INTER_LINEAR)
    D = cv2.resize(disp, (W, H), interpolation=cv2.INTER_NEAREST) * sx
    V = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    del sy
    return L, R, D, V


def crop(left, right, disp, valid, top: int, lft: int, h: int, w: int):
    sl = (slice(top, top + h), slice(lft, lft + w))
    return left[sl], right[sl], disp[sl], valid[sl]


def vflip(left, right, disp, valid):
    return left[::-1].copy(), right[::-1].copy(), disp[::-1].copy(), valid[::-1].copy()


def photometric(img, rng, cfg: AugmentConfig):
    x = img.astype(np.float32) / 255.0
    x = np.clip(x, 0, 1) ** rng.uniform(*cfg.gamma)
    x = x * 255.0 * rng.uniform(*cfg.gain) + rng.uniform(*cfg.offset)
    x = x + rng.normal(0, rng.uniform(*cfg.noise_sigma), x.shape)
    return np.clip(x, 0, 255).astype(np.float32)


def augment(left, right, disp, valid, rng: np.random.Generator, cfg: AugmentConfig):
    left, right = left.astype(np.float32), right.astype(np.float32)
    disp = np.nan_to_num(disp.astype(np.float32), nan=0.0)
    ch, cw = cfg.crop
    s = 2.0 ** rng.uniform(*cfg.log2_scale)
    s = max(s, ch / left.shape[0] + 1e-3, cw / left.shape[1] + 1e-3)  # the crop must fit
    left, right, disp, valid = scale(left, right, disp, valid, s)
    top = int(rng.integers(0, left.shape[0] - ch + 1))
    lft = int(rng.integers(0, left.shape[1] - cw + 1))
    left, right, disp, valid = crop(left, right, disp, valid, top, lft, ch, cw)
    if rng.random() < cfg.vflip_prob:
        left, right, disp, valid = vflip(left, right, disp, valid)
    if cfg.photometric:
        left, right = photometric(left, rng, cfg), photometric(right, rng, cfg)
    return left, right, disp, valid
