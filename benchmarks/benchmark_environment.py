"""Phase 0 infrastructure benchmark.

Measures (wall clock, time.perf_counter, warm-up + repeats):
  1. dense float64 matrix product 1024x1024 (BLAS reference for this machine),
  2. synthetic dataset generation at several (cameras, points) sizes,
  3. reference projection of 100k points into one camera,
  4. dataset save + load (with checksum verification) round trip.

These are timings of the data infrastructure, NOT reconstruction results.
Outputs JSON and CSV (plus the full system inventory) under
benchmark.output_dir (default outputs/benchmarks/phase0).

Usage (from the repository root):
    python benchmarks/benchmark_environment.py
    python benchmarks/benchmark_environment.py --repeats 5 --warmup 1   # quick run
"""

from __future__ import annotations

import argparse
import copy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.io import load_dataset, save_dataset  # noqa: E402
from mv3d.datasets.synthetic import _reference_project, generate_synthetic_dataset  # noqa: E402
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.evaluation.timing import benchmark, cuda_available, cuda_synchronize, write_results  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    b = cfg["benchmark"]
    repeats = args.repeats or int(b["repeats"])
    warmup = int(b["warmup"]) if args.warmup is None else args.warmup
    out_dir = Path(args.out_dir or b["output_dir"])
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    sync = cuda_synchronize if cuda_available() else None

    results = []
    run = lambda fn, name, **params: results.append(  # noqa: E731
        benchmark(fn, name, repeats=repeats, warmup=warmup, sync=sync, params=params))

    # 1. BLAS reference.
    rng = stream_rng(int(cfg["seed"]), "benchmark")
    A, B = rng.standard_normal((1024, 1024)), rng.standard_normal((1024, 1024))
    run(lambda: A @ B, "numpy_matmul_f64", n=1024)

    # 2. Generation scaling.
    for n_cam, n_pts in b["scaling"]:
        c = copy.deepcopy(cfg)
        c["dataset"]["trajectory"]["num_cameras"] = int(n_cam)
        c["dataset"]["scene"]["num_points"] = int(n_pts)
        run(lambda c=c: generate_synthetic_dataset(c), "generate_synthetic_dataset",
            num_cameras=int(n_cam), num_points=int(n_pts))

    # 3. Reference projection throughput.
    ds = generate_synthetic_dataset(cfg)
    X = stream_rng(int(cfg["seed"]), "benchmark_points").uniform(-1, 1, size=(100_000, 3))
    run(lambda: _reference_project(ds.cameras[0], X), "reference_projection", num_points=100_000)

    # 4. Save/load round trip.
    tmp = Path(tempfile.mkdtemp(prefix="mv3d_bench_"))
    try:
        target = tmp / "ds"

        def roundtrip():
            save_dataset(ds, target, config=cfg, overwrite=True)
            load_dataset(target)

        run(roundtrip, "save_load_roundtrip", num_cameras=ds.num_cameras, num_points=ds.num_points,
            num_observations=len(ds.observations))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    info = collect_system_info(REPO_ROOT)
    extra = {"description": "Phase 0 infrastructure benchmark (not reconstruction results)",
             "config": cfg["benchmark"], "seed": cfg["seed"], "system": info,
             "timer": "time.perf_counter; GC disabled inside each timed call",
             "gpu_timing": "CUDA synchronised" if sync else "not applicable: no PyTorch+CUDA; CPU-only timings"}
    write_results(results, out_dir / "benchmark_phase0.json", out_dir / "benchmark_phase0.csv", extra=extra)

    print(f"{'benchmark':<28} {'params':<40} {'median ms':>10} {'mean ms':>10} {'p95 ms':>10}")
    for r in results:
        params = ", ".join(f"{k}={v}" for k, v in r.params.items())
        print(f"{r.name:<28} {params:<40} {r.median_s * 1e3:>10.3f} {r.mean_s * 1e3:>10.3f} {r.p95_s * 1e3:>10.3f}")
    print(f"process RSS after run: {results[-1].rss_after_bytes / 2**20:.1f} MiB; "
          f"peak working set: {results[-1].peak_wset_bytes / 2**20 if results[-1].peak_wset_bytes else float('nan'):.1f} MiB")
    print(f"GPU memory: {results[-1].gpu_memory}")
    print(f"Wrote {out_dir / 'benchmark_phase0.json'} and {out_dir / 'benchmark_phase0.csv'}")
    return 0


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    sys.exit(main())
