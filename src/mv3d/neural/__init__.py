"""neural: learned features, learned stereo and their training (Phase 6). Optional.

Everything here needs PyTorch; nothing else in :mod:`mv3d` imports this package, so the
classical pipeline runs without PyTorch or downloaded weights. Third-party reference
code and weights are not part of the repository: ``scripts/fetch_neural_assets.py``
clones them at pinned commits into ``third_party/`` (ignored by git).

* :mod:`mv3d.neural.stereo` - RAFT-Stereo adapter (pre/post-processing, checkpoint
  loading, inference in this package's disparity convention) and a small stereo network
  of our own (:mod:`mv3d.neural.stereo.tiny`);
* :mod:`mv3d.neural.features` - SuperPoint / SIFT + LightGlue wrappers returning
  :class:`mv3d.features.detection.Features` and match index arrays;
* :mod:`mv3d.neural.training` - dataset, augmentations, losses, trainer, checkpoints.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY = Path(os.environ.get("MV3D_THIRD_PARTY", REPO_ROOT / "third_party"))


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None
