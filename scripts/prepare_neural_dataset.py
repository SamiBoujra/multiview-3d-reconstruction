"""Generate the Phase 6 synthetic stereo dataset (rectified pairs with exact ground truth).

Writes ``<root>/<name>/<split>/s<seed>_r<k>.npz`` and ``<root>/<name>/manifest.json``
(generator version, git commit, configuration, and per pair: split, scene seed, rig,
camera, baseline, photometry, ground-truth checks and texture statistics).

Splits are scene-level: each split draws scene seeds from its own range, every texture is
generated from the scene seed, and the manifest records a texture fingerprint per scene;
the script fails if any seed or fingerprint appears in two splits.

Usage (repository root):
    python scripts/prepare_neural_dataset.py --smoke      # a few scenes per split
    python scripts/prepare_neural_dataset.py              # full dataset (configs/phase6.yaml)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mv3d.core.config import load_config  # noqa: E402
from mv3d.datasets.stereo_synthetic import (GENERATOR_VERSION, build_faces, render_pair,  # noqa: E402
                                            sample_scene, save_sample, texture_hash)


def _scene_job(args):
    split, family, seed, rigs, width, height, out_dir = args
    spec = sample_scene(seed, family)
    fc = build_faces(spec)
    th = texture_hash(fc[0])
    entries = []
    for k in range(rigs):
        s = render_pair(spec, k, width, height, faces_classes=fc)
        rel = f"{split}/s{seed}_r{k}.npz"
        save_sample(Path(out_dir) / rel, s)
        entries.append({"file": rel, "split": split, "scene_seed": seed, "family": family, "texture_hash": th,
                        "scene": spec, **s.meta})
    return entries


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "phase6.yaml"))
    ap.add_argument("--smoke", action="store_true", help="few scenes per split, name suffix _smoke")
    ap.add_argument("--out", default=None, help="output folder (default <root>/<name>)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    d = cfg["phase6"]["dataset"]
    name = d["name"] + ("_smoke" if args.smoke else "")
    out = Path(args.out) if args.out else REPO_ROOT / d["root"] / name
    jobs = []
    for split, s in d["splits"].items():
        (out / split).mkdir(parents=True, exist_ok=True)
        n = int(d["smoke"][split]) if args.smoke else int(s["scenes"])
        for i in range(n):
            jobs.append((split, s["family"], int(s["seed_base"]) + i, int(d["rigs_per_scene"]), int(d["width"]),
                         int(d["height"]), str(out)))
    t = time.perf_counter()
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for e in ex.map(_scene_job, jobs, chunksize=1):
            entries.extend(e)
    elapsed = time.perf_counter() - t
    # scene-level separation checks
    by_split: dict[str, set] = {}
    for e in entries:
        by_split.setdefault(e["split"], set()).update({("seed", e["scene_seed"]), ("tex", e["texture_hash"])})
    names = list(by_split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = by_split[a] & by_split[b]
            if shared:
                raise RuntimeError(f"splits {a} and {b} share {sorted(shared)[:5]}")
    size = sum(p.stat().st_size for p in out.rglob("*.npz"))
    manifest = {"generator_version": GENERATOR_VERSION, "git_commit": git_commit(), "config": d, "name": name,
                "num_pairs": len(entries), "bytes": size, "generation_time_s": elapsed, "workers": args.workers,
                "pairs": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    counts = {s: sum(e["split"] == s for e in entries) for s in names}
    print(f"{len(entries)} pairs {counts} in {elapsed:.1f} s, {size / 2**20:.0f} MiB -> {out}")
    print("max disparity formula error %.2e px, max row error %.2e px" % (
        max(e["max_disparity_formula_error_px"] for e in entries), max(e["max_row_error_px"] for e in entries)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
