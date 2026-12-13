"""Generate a deterministic synthetic multi-view dataset.

Usage (from the repository root):
    python scripts/generate_synthetic_dataset.py
    python scripts/generate_synthetic_dataset.py --config configs/synthetic.yaml --overwrite
    python scripts/generate_synthetic_dataset.py --set dataset.noise.sigma_px=0.5 \
        --set dataset.outliers.fraction=0.05 --set dataset.name=orbit8_box500_noisy_v1

The dataset is written to <dataset.output_root>/<dataset.name>/ unless
--out-dir is given. Existing datasets are never overwritten without --overwrite.
"""

from __future__ import annotations

import argparse
import json
import sys

from _common import repo_path

from mv3d.core.config import load_config
from mv3d.datasets.io import save_dataset
from mv3d.datasets.synthetic import generate_synthetic_dataset
from mv3d.evaluation.timing import Timer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. dataset.noise.sigma_px=0.5 (repeatable)")
    ap.add_argument("--out-dir", default=None, help="explicit output directory (overrides output_root/name)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dataset directory")
    ap.add_argument("--no-images", action="store_true", help="skip PNG point visualisations")
    args = ap.parse_args(argv)

    cfg = load_config(repo_path(args.config), args.overrides)
    dcfg = cfg["dataset"]
    out_dir = repo_path(args.out_dir) if args.out_dir else repo_path(dcfg["output_root"]) / dcfg["name"]

    with Timer() as t_gen:
        ds = generate_synthetic_dataset(cfg)
    with Timer() as t_save:
        save_dataset(ds, out_dir, config=cfg, overwrite=args.overwrite)
    if dcfg["export"]["point_images"] and not args.no_images:
        from mv3d.visualization.observations import render_point_images

        render_point_images(ds, out_dir / "images")

    stats = ds.metadata["statistics"]
    print(json.dumps(stats, indent=2))
    print(f"generation {t_gen.seconds * 1e3:.2f} ms, save {t_save.seconds * 1e3:.2f} ms")
    print(f"Dataset written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
