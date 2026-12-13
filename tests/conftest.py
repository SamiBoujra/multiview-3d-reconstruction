"""Shared fixtures. Tests never write inside the repository: they use tmp_path."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from mv3d.core.config import apply_override, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

# Tolerance for comparing noise-free observations with an independent
# projection. Pixel coordinates are <= ~1e3 and each projection is ~20 float64
# operations with relative rounding error 2.2e-16, so the expected discrepancy
# is O(1e-12) px (measured: ~1e-13 px). 1e-9 px leaves 3 orders of magnitude
# of margin while still being 8 orders below any physically meaningful error.
PIXEL_ATOL = 1e-9


@pytest.fixture(scope="session")
def base_cfg() -> dict:
    return load_config(REPO_ROOT / "configs" / "synthetic.yaml")


@pytest.fixture
def make_cfg(base_cfg):
    def _make(*overrides: str) -> dict:
        cfg = copy.deepcopy(base_cfg)
        for o in overrides:
            apply_override(cfg, o)
        return cfg

    return _make
