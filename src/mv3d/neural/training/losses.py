"""Losses and metrics for disparity networks.

:func:`sequence_loss` reproduces RAFT-Stereo's ``sequence_loss`` (``train_stereo.py`` at
the pinned commit) in this package's disparity convention. For predictions
``d_1 .. d_T`` (``T >= 2``):

    L = sum_t  g^(T - t) * mean_{p in Omega} |d_t(p) - d_gt(p)|,    g = gamma^(15 / (T - 1))

with ``Omega = {valid >= 0.5 and |d_gt| < max_disp}``. The exponent ``15 / (T - 1)``
makes the weight of the first prediction ``gamma^15`` whatever ``T`` is (the authors'
"adjusted loss gamma"); defaults ``gamma = 0.9``, ``max_disp = 700``. With one
prediction (``T = 1``, e.g. the small network) the loss is the plain masked L1. The
absolute value makes the loss independent of the sign convention.
"""

from __future__ import annotations

from typing import Sequence

import torch


def valid_mask(d_gt: torch.Tensor, valid: torch.Tensor, max_disp: float = 700.0) -> torch.Tensor:
    return (valid >= 0.5) & (d_gt.abs() < max_disp)


def sequence_loss(preds: Sequence[torch.Tensor], d_gt: torch.Tensor, valid: torch.Tensor, gamma: float = 0.9,
                  max_disp: float = 700.0) -> tuple[torch.Tensor, dict[str, float]]:
    n = len(preds)
    if n < 1:
        raise ValueError("no predictions")
    m = valid_mask(d_gt, valid, max_disp)
    if not m.any():
        raise ValueError("no valid pixels")
    g = gamma ** (15.0 / (n - 1)) if n > 1 else 1.0
    loss = d_gt.new_zeros(())
    for i, p in enumerate(preds):
        w = g ** (n - i - 1)
        loss = loss + w * (p.float() - d_gt).abs()[m].mean()
    return loss, disparity_metrics(preds[-1].detach(), d_gt, m)


@torch.no_grad()
def disparity_metrics(d: torch.Tensor, d_gt: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    e = (d.float() - d_gt).abs()[mask]
    return {"epe": e.mean().item(), "bad1": (e > 1).float().mean().item(), "bad2": (e > 2).float().mean().item(),
            "bad3": (e > 3).float().mean().item()}
