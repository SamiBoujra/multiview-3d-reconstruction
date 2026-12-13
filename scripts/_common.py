"""Helpers shared by the CLI scripts (not part of the mv3d package)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(p: str | Path) -> Path:
    """Resolve a config/CLI path: absolute paths unchanged, relative ones from the repo root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
