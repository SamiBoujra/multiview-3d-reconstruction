"""Shared plotting style (matplotlib, headless-safe)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # figures are written to disk; never require a display

import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (validated reference palette): identity, never rank.
POINTS = "#257de0"  # slot 1 - 3D points / inlier observations
CAMERAS = "#f47230"  # slot 2 - cameras / frustums
OUTLIER = "#ec4647"  # outliers, always paired with an 'x' marker (not colour alone)
TARGET = "#191919"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#d9d9d9"

RC = {
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
}


def apply_style() -> None:
    plt.rcParams.update(RC)


def save(fig: "plt.Figure", path) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
