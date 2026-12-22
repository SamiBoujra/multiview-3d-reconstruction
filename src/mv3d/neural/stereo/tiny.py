"""A small stereo network of our own, trained from scratch (Phase 6, educational baseline).

Architecture (all sizes for an input ``(N, 3, H, W)``, ``H, W`` multiples of 4):

1. shared feature encoder ``f_theta`` (same weights for both images), 1/4 resolution:
   conv 5x5 s2 (3->32) - conv 3x3 (32->32) - conv 3x3 s2 (32->64) - 2 residual blocks (64)
   - conv 1x1 (64->C), ``C = 48``; output ``F_L, F_R`` of shape ``(N, C, H/4, W/4)``;
2. horizontal correlation volume, ``D = max_disp / 4`` levels (default 192 / 4 = 48):

       S(p, k) = < F_L(p), F_R(p - k) > / sqrt(C),     k = 0 .. D-1  (1/4-res pixels)

   a *similarity* (large = good match), zero where ``p - k`` leaves the image;
3. regularisation: the ``D`` levels are treated as channels of a 2D U-Net-lite
   (D -> 64 -> 96 at 1/8 -> 64 -> D, with skip), which also sees the left features
   (concatenated), and outputs refined similarities ``S'`` (residual: ``S' = S + g(S, F_L)``);
4. soft-argmax over the similarity (equivalently a soft-argmin over the cost ``-S'``):

       d_quarter(p) = sum_k k * softmax_k(S'(p, k)),     d = 4 * upsample_x4(d_quarter)

   (multiplying by 4 converts 1/4-res disparity to full-res pixels; bilinear upsampling).

``forward(left, right, iters=None, test_mode=False)`` follows RAFT-Stereo's interface:
training mode returns ``[d]`` (a list, so :func:`mv3d.neural.training.losses.sequence_loss`
applies with ``T = 1``), test mode returns ``(d_quarter, d)``. The output is the
disparity itself (positive), so :class:`mv3d.neural.stereo.inference.StereoPredictor`
uses ``sign=+1``. Inputs are grey levels in [0, 255], normalised to [-1, 1] as in
RAFT-Stereo.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = _conv(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class TinyStereo(nn.Module):
    def __init__(self, max_disp: int = 192, feat: int = 48):
        super().__init__()
        if max_disp % 4:
            raise ValueError("max_disp must be a multiple of 4")
        self.D = max_disp // 4
        self.feat = feat
        self.encoder = nn.Sequential(_conv(3, 32, 5, 2), _conv(32, 32), _conv(32, 64, 3, 2), _Res(64), _Res(64),
                                     nn.Conv2d(64, feat, 1))
        D = self.D
        self.down0 = _conv(D + feat, 64)
        self.down1 = _conv(64, 96, 3, 2)
        self.mid = _conv(96, 96)
        self.up1 = _conv(96 + 64, 64)
        self.out = nn.Conv2d(64, D, 3, 1, 1)

    def correlation(self, fl: torch.Tensor, fr: torch.Tensor) -> torch.Tensor:
        N, C, H, W = fl.shape
        vol = fl.new_zeros(N, self.D, H, W)
        for k in range(self.D):
            if k == 0:
                vol[:, 0] = (fl * fr).sum(1)
            elif k < W:
                vol[:, k, :, k:] = (fl[..., k:] * fr[..., :-k]).sum(1)
        return vol / C ** 0.5

    def forward(self, left, right, iters=None, test_mode=False):
        l = 2 * (left / 255.0) - 1
        r = 2 * (right / 255.0) - 1
        f = self.encoder(torch.cat([l, r], 0))
        fl, fr = f.chunk(2, 0)
        S = self.correlation(fl, fr)
        x0 = self.down0(torch.cat([S, fl], 1))
        x1 = self.mid(self.down1(x0))
        x1 = F.interpolate(x1, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        S = S + self.out(self.up1(torch.cat([x1, x0], 1)))
        p = torch.softmax(S, dim=1)
        k = torch.arange(self.D, device=S.device, dtype=S.dtype).view(1, -1, 1, 1)
        dq = (p * k).sum(1, keepdim=True)
        d = 4.0 * F.interpolate(dq, scale_factor=4, mode="bilinear", align_corners=False)
        if test_mode:
            return dq, d
        return [d]
