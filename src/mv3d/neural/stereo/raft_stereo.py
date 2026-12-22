"""RAFT-Stereo (Lipson, Teed & Deng, 3DV 2021) - adapter around the authors' code.

The network is the authors' implementation (https://github.com/princeton-vl/RAFT-Stereo,
MIT licence), cloned at a pinned commit into ``third_party/RAFT-Stereo`` by
``scripts/fetch_neural_assets.py``; it is imported from there, not copied. This module
only builds it with the authors' default hyper-parameters, loads checkpoints and fixes
two interface points:

* **sign**: the network predicts the horizontal flow ``u_R - u_L`` of the left image
  (``core/stereo_datasets.py`` builds its targets as ``flow = -disp``), so the disparity
  in this package's convention is ``d = -flow``;
* **mixed precision**: the authors' code uses ``torch.cuda.amp.autocast`` (deprecated);
  :func:`import_raft_stereo` rebinds that name in ``core.raft_stereo`` to
  ``torch.amp.autocast('cuda', ...)``, which does the same.

Model defaults (``train_stereo.py`` at the pinned commit): hidden_dims 128x3,
corr_implementation "reg", corr_levels 4, corr_radius 4, n_downsample 2,
context_norm "batch", n_gru_layers 3, slow_fast_gru False, shared_backbone False.
"""

from __future__ import annotations

import functools
import sys
from argparse import Namespace
from pathlib import Path

import torch

from mv3d.neural import THIRD_PARTY

PINNED_COMMIT = "6e93ed2169bd858dbb43033988563f3b0bb49506"
DEFAULT_ARGS = dict(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=False, corr_levels=4,
                    corr_radius=4, n_downsample=2, context_norm="batch", slow_fast_gru=False, n_gru_layers=3,
                    mixed_precision=False)
CHECKPOINTS = {  # name -> (file, architecture overrides from the authors' README demo commands)
    "sceneflow": ("raftstereo-sceneflow.pth", {}),
    "middlebury": ("raftstereo-middlebury.pth", {}),
    "eth3d": ("raftstereo-eth3d.pth", {}),
    "realtime": ("raftstereo-realtime.pth", {"shared_backbone": True, "n_downsample": 3, "n_gru_layers": 2,
                                              "slow_fast_gru": True}),
}


def raft_dir() -> Path:
    return THIRD_PARTY / "RAFT-Stereo"


def checkpoint_path(name: str) -> Path:
    if name in CHECKPOINTS:
        return THIRD_PARTY / "raft_models" / CHECKPOINTS[name][0]
    return Path(name)


@functools.lru_cache(maxsize=1)
def import_raft_stereo():
    """Import ``RAFTStereo`` from the pinned clone (raises with instructions if missing)."""
    d = raft_dir()
    if not (d / "core" / "raft_stereo.py").exists():
        raise FileNotFoundError(f"RAFT-Stereo code not found in {d}; run scripts/fetch_neural_assets.py")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import core.raft_stereo as rs  # noqa: PLC0415  (third-party package named 'core')

    def autocast(enabled=True):
        return torch.amp.autocast("cuda", enabled=enabled and torch.cuda.is_available())

    rs.autocast = autocast
    return rs.RAFTStereo


def build(mixed_precision: bool = False, **overrides) -> torch.nn.Module:
    args = Namespace(**(DEFAULT_ARGS | overrides | {"mixed_precision": mixed_precision}))
    return import_raft_stereo()(args)


def load(name_or_path: str, mixed_precision: bool = False, device="cpu", **overrides) -> torch.nn.Module:
    """Build the model for a released checkpoint (or a path) and load its weights."""
    arch = CHECKPOINTS.get(name_or_path, (None, {}))[1]
    model = build(mixed_precision, **(arch | overrides))
    state = torch.load(checkpoint_path(name_or_path), map_location="cpu", weights_only=True)
    if "model" in state and isinstance(state["model"], dict):  # our own training checkpoints
        state = state["model"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device)


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": tot, "trainable": tr, "frozen": tot - tr}
