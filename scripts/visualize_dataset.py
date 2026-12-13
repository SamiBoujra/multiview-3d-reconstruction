"""Produce the Phase 0 figures for a stored dataset.

Usage (from the repository root):
    python scripts/visualize_dataset.py --dataset data/synthetic/orbit8_box500_v1
    python scripts/visualize_dataset.py --dataset data/synthetic/orbit8_box500_noisy_v1 --prefix noisy_

Writes PNG figures and a self-contained HTML viewer to --out-dir
(default outputs/figures/phase0).
"""

from __future__ import annotations

import argparse
import sys

from _common import repo_path

from mv3d.datasets.io import load_dataset
from mv3d.visualization.cameras import plot_scene_3d, plot_topdown, write_html_viewer
from mv3d.visualization.observations import (
    plot_noise_histogram,
    plot_observation_grid,
    plot_visibility_histogram,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/synthetic/orbit8_box500_v1")
    ap.add_argument("--out-dir", default="outputs/figures/phase0")
    ap.add_argument("--prefix", default="", help="filename prefix, e.g. 'noisy_'")
    args = ap.parse_args(argv)

    ds = load_dataset(repo_path(args.dataset))
    out = repo_path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = args.prefix
    written = [out / f"{p}scene_3d.png", out / f"{p}trajectory_topdown.png",
               out / f"{p}observations_grid.png", out / f"{p}visibility_histogram.png",
               out / f"{p}point_cloud_viewer.html"]
    plot_scene_3d(ds, written[0])
    plot_topdown(ds, written[1])
    plot_observation_grid(ds, written[2])
    plot_visibility_histogram(ds, written[3])
    write_html_viewer(ds, written[4])
    noise_path = out / f"{p}noise_histogram.png"
    if plot_noise_histogram(ds, noise_path):
        written.append(noise_path)
    else:
        print("Noise histogram skipped: dataset has sigma_px = 0 (noise-free).")
    for w in written:
        print(f"wrote {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
