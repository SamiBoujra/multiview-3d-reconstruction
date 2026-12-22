"""SuperPoint / SIFT keypoints and LightGlue matching, as :class:`Features` and index pairs.

Third-party code (not copied into this repository; installed from the pinned clone
``third_party/LightGlue``, commit 5a650c4, by ``scripts/fetch_neural_assets.py``):

* LightGlue (Lindenberger, Sarlin & Pollefeys, ICCV 2023), code and LightGlue weights
  Apache-2.0;
* SuperPoint (DeTone, Malisiewicz & Rabinovich, CVPRW 2018): the inference file and
  weights shipped with LightGlue follow Magic Leap's licence, "academic or non-profit
  organization noncommercial research use only" - used here for research evaluation
  only; the weights are downloaded at run time to the PyTorch hub cache, never committed;
* SIFT for LightGlue: LightGlue's own extractor (OpenCV backend, RootSIFT descriptors,
  scales and orientations passed to the matcher), as required by its ``sift_lightglue``
  weights.

Coordinates. SuperPoint keypoints are integer indices of the full-resolution score map,
i.e. zero-based pixel centres - this package's convention. LightGlue's SIFT returns
OpenCV positions unchanged; Phase 3 measured OpenCV SIFT positions to be offset by
+0.25 px (:data:`mv3d.features.detection.SIFT_OFFSET_PX`). That correction is *not*
applied by default here (``correct_offset=False``); experiments evaluate both.
Images are processed at their native resolution (``resize=None``; LightGlue's default
would resize the long side to 1024 px).
"""

from __future__ import annotations

import numpy as np
import torch

from mv3d.features.detection import SIFT_OFFSET_PX, Features


def _device(device):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _image_tensor(img: np.ndarray, device) -> torch.Tensor:
    a = np.asarray(img)
    if a.ndim != 2:
        raise ValueError("expected a grey image")
    return torch.from_numpy(a.astype(np.float32) / 255.0)[None].to(device)


class LearnedFeatures(Features):
    """:class:`Features` plus the raw LightGlue feature dict (kept for matching)."""

    lg: dict | None = None


def _to_features(pred: dict, method: str, correct_offset: bool) -> Features:
    kp = pred["keypoints"][0].double().cpu().numpy()
    n = kp.shape[0]
    if correct_offset:
        kp = kp - SIFT_OFFSET_PX
    desc = pred["descriptors"][0].float().cpu().numpy()
    scales = pred.get("scales")
    oris = pred.get("oris")
    f = LearnedFeatures(uv=kp, size=scales[0].cpu().numpy().astype(np.float64) if scales is not None else np.full(n, np.nan),
                        angle=np.degrees(oris[0].cpu().numpy()).astype(np.float64) if oris is not None else np.zeros(n),
                        response=pred["keypoint_scores"][0].cpu().numpy().astype(np.float64)
                        if "keypoint_scores" in pred else np.zeros(n),
                        octave=np.zeros(n, np.int64), descriptors=desc, method=method)
    f.lg = pred
    return f


class Extractor:
    """``kind``: ``superpoint`` or ``sift`` (LightGlue's SIFT)."""

    def __init__(self, kind: str = "superpoint", max_keypoints: int = 2048, device=None, correct_offset: bool = False,
                 **conf):
        from lightglue import SIFT, SuperPoint  # noqa: PLC0415

        self.kind = kind
        self.device = _device(device)
        self.correct_offset = bool(correct_offset) and kind == "sift"
        if kind == "superpoint":
            self.net = SuperPoint(max_num_keypoints=max_keypoints, **conf).eval().to(self.device)
        elif kind == "sift":
            self.net = SIFT(max_num_keypoints=max_keypoints, **conf).eval().to(self.device)
        else:
            raise ValueError(f"unknown extractor {kind!r}")

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> Features:
        pred = self.net.extract(_image_tensor(img, self.device), resize=None)
        return _to_features(pred, f"{self.kind}_lg", self.correct_offset)


class Matcher:
    """LightGlue for ``features`` in {superpoint, sift} (default configuration of the authors:
    9 layers, depth_confidence 0.95, width_confidence 0.99, filter_threshold 0.1)."""

    def __init__(self, features: str = "superpoint", device=None, **conf):
        from lightglue import LightGlue  # noqa: PLC0415

        self.device = _device(device)
        self.net = LightGlue(features=features, **conf).eval().to(self.device)

    @torch.no_grad()
    def __call__(self, f1: Features, f2: Features) -> tuple[np.ndarray, np.ndarray]:
        """Matches ``(M, 2)`` (indices into ``f1``, ``f2``) and their confidences ``(M,)``."""
        if len(f1) == 0 or len(f2) == 0:
            return np.zeros((0, 2), np.int64), np.zeros(0)
        out = self.net({"image0": f1.lg, "image1": f2.lg})
        m = out["matches"][0].cpu().numpy().astype(np.int64)
        s = out["scores"][0].float().cpu().numpy()
        return m, s
