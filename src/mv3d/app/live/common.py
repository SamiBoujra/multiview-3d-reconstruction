"""Environment and capability checks shared by the live jobs (no Qt, no PyTorch import)."""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
EXPERIMENTS = REPO_ROOT / "experiments"
THIRD_PARTY = Path(os.environ.get("MV3D_THIRD_PARTY", REPO_ROOT / "third_party"))
STEREO_DATASET = REPO_ROOT / "data" / "neural_stereo" / "stereo_v1"

LEARNED_STEREO = ("raft_sceneflow", "raft_middlebury", "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch")
CLASSICAL_STEREO = ("bm_zncc", "sgm_census", "sgm_zncc", "opencv_sgbm", "patchmatch")
RAFT_FILES = {"raft_sceneflow": "raft_models/raftstereo-sceneflow.pth",
              "raft_middlebury": "raft_models/raftstereo-middlebury.pth"}
OWN_CHECKPOINTS = {"raft_ft_frozen_encoder": "outputs/training/raft_ft_frozen_encoder/best.pth",
                   "raft_ft_full": "outputs/training/raft_ft_full/best.pth",
                   "tiny_scratch": "outputs/training/tiny_scratch/best.pth"}


def experiments_on_path() -> None:
    """Make ``experiments/`` importable (the experiment scripts hold the exact evaluation code)."""
    for p in (str(REPO_ROOT / "src"), str(EXPERIMENTS)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_phase_config(name: str = "phase6") -> dict[str, Any]:
    from mv3d.core.config import load_config

    return load_config(REPO_ROOT / "configs" / f"{name}.yaml")


@lru_cache(maxsize=1)
def torch_status() -> dict[str, Any]:
    """``installed``, ``cuda`` and ``device`` without importing torch unless it is installed."""
    if importlib.util.find_spec("torch") is None:
        return {"installed": False, "cuda": False, "device": "cpu", "device_name": None, "version": None}
    import torch

    cuda = bool(torch.cuda.is_available())
    return {"installed": True, "cuda": cuda, "device": "cuda" if cuda else "cpu",
            "device_name": torch.cuda.get_device_name(0) if cuda else None, "version": torch.__version__}


def checkpoint_status(method: str) -> tuple[bool, str]:
    """Whether a learned stereo model can run here, and why not."""
    if method in CLASSICAL_STEREO:
        return True, "classical (CPU)"
    if not torch_status()["installed"]:
        return False, "PyTorch not installed (pip install -e .[neural])"
    if method in RAFT_FILES:
        if not (THIRD_PARTY / "RAFT-Stereo" / "core" / "raft_stereo.py").exists():
            return False, "RAFT-Stereo code missing (python scripts/fetch_neural_assets.py)"
        p = THIRD_PARTY / RAFT_FILES[method]
        return (p.exists(), str(p) if p.exists() else f"{p} missing (python scripts/fetch_neural_assets.py)")
    if method in OWN_CHECKPOINTS:
        if method.startswith("raft") and not (THIRD_PARTY / "RAFT-Stereo" / "core" / "raft_stereo.py").exists():
            return False, "RAFT-Stereo code missing (python scripts/fetch_neural_assets.py)"
        p = REPO_ROOT / OWN_CHECKPOINTS[method]
        return (p.exists(), str(p) if p.exists() else f"{p} missing (python scripts/train_stereo.py --run {method})")
    return False, f"unknown method {method}"


def lightglue_status() -> tuple[bool, str]:
    if not torch_status()["installed"]:
        return False, "PyTorch not installed"
    if importlib.util.find_spec("lightglue") is None:
        return False, "LightGlue not installed (python scripts/fetch_neural_assets.py)"
    return True, "LightGlue available (weights are downloaded by LightGlue on first use)"


def stereo_dataset_available() -> bool:
    return (STEREO_DATASET / "manifest.json").exists()


def device_label(device: str) -> str:
    """Human-readable hardware label for a live measurement."""
    import platform

    if device == "cuda":
        ts = torch_status()
        return f"GPU: {ts['device_name']} (torch {ts['version']})"
    return f"CPU: {platform.processor() or platform.machine()}"
