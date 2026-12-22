"""Disparity inference for stereo networks, in this package's convention (``d = u_L - u_R``).

:class:`StereoPredictor` wraps any module with the RAFT-Stereo call signature
``model(left, right, iters=..., test_mode=True) -> (low_res_flow, flow_up)`` (the small
network of :mod:`mv3d.neural.stereo.tiny` follows it too), with

* grey or RGB uint8 input, replicated to 3 channels, values in [0, 255];
* replicate padding to a multiple of ``divis_by`` and cropping back;
* ``sign``: ``-1`` for networks predicting flow ``u_R - u_L`` (RAFT-Stereo), ``+1`` for
  networks predicting disparity directly;
* optional mixed precision (CUDA autocast; the network decides which parts use it),
  batched inference, and an optional validity mask (predictions outside it set to NaN).

Timing: :meth:`timed` synchronises the device before and after the forward pass.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from mv3d.neural.stereo.preprocessing import Padder, to_tensor


class StereoPredictor:
    def __init__(self, model: torch.nn.Module, iters: int = 32, sign: float = -1.0, divis_by: int = 32,
                 device: str | torch.device | None = None, mixed_precision: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.iters = int(iters)
        self.sign = float(sign)
        self.divis_by = int(divis_by)
        self.mixed_precision = bool(mixed_precision) and self.device.type == "cuda"
        if hasattr(self.model, "args"):
            self.model.args.mixed_precision = self.mixed_precision

    @torch.no_grad()
    def predict_batch(self, lefts: Sequence[np.ndarray], rights: Sequence[np.ndarray]) -> np.ndarray:
        L = torch.cat([to_tensor(x) for x in lefts]).to(self.device)
        R = torch.cat([to_tensor(x) for x in rights]).to(self.device)
        pad = Padder(L.shape, self.divis_by)
        L, R = pad(L, R)
        _, flow = self.model(L, R, iters=self.iters, test_mode=True)
        d = self.sign * pad.unpad(flow.float())[:, 0]
        return d.cpu().numpy().astype(np.float32)

    def predict(self, left: np.ndarray, right: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        d = self.predict_batch([left], [right])[0]
        if valid is not None:
            d = np.where(valid, d, np.nan).astype(np.float32)
        return d

    def timed(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        d = self.predict(left, right)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return d, time.perf_counter() - t
