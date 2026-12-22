"""PyTorch dataset over ``scripts/prepare_neural_dataset.py`` output.

Each item: ``left``, ``right`` ``(3, H, W)`` float32 grey levels (grey replicated to three
channels), ``disp`` ``(1, H, W)`` float32 (0 where invalid), ``valid`` ``(1, H, W)``
float32, plus ``index``. Training items are augmented
(:mod:`mv3d.neural.training.augmentations`) with a generator seeded by
``(seed, epoch, index)``, so a run is reproducible for a fixed number of workers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from mv3d.datasets.stereo_synthetic import load_sample
from mv3d.neural.training.augmentations import AugmentConfig, augment


def read_manifest(root: str | Path) -> dict:
    return json.loads((Path(root) / "manifest.json").read_text())


def split_entries(root: str | Path, split: str) -> list[dict]:
    return [e for e in read_manifest(root)["pairs"] if e["split"] == split]


class StereoDataset(Dataset):
    def __init__(self, root: str | Path, split: str, augment_cfg: AugmentConfig | None = None, seed: int = 0,
                 limit: int | None = None):
        self.root = Path(root)
        self.entries = split_entries(root, split)[:limit]
        if not self.entries:
            raise ValueError(f"no pairs for split {split!r} in {root}")
        self.aug = augment_cfg
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.entries)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, i: int) -> dict:
        s = load_sample(self.root / self.entries[i]["file"])
        L, R, D, V = s.left, s.right, s.disparity, s.valid
        if self.aug is not None:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            L, R, D, V = augment(L, R, D, V, rng, self.aug)
        D = np.nan_to_num(np.asarray(D, np.float32), nan=0.0)

        def img(x):
            return torch.from_numpy(np.repeat(np.asarray(x, np.float32)[None], 3, axis=0))

        return {"left": img(L), "right": img(R), "disp": torch.from_numpy(D)[None],
                "valid": torch.from_numpy(np.asarray(V, np.float32))[None], "index": i}
