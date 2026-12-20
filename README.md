# Robust and Computationally Efficient Multi-View 3D Reconstruction

**Geometric and learning-based approaches.** This is an independent research project.

The aim is a complete multi-view reconstruction pipeline: calibration, features and
matching, structure from motion, bundle adjustment, and dense multi-view stereo. The
project then studies four questions about that pipeline:

* **geometric accuracy** against exact (synthetic) and measured (DTU, ETH3D) ground truth;
* **robustness** to pixel noise, outlier correspondences and missing observations;
* **computational efficiency**: runtime and memory on CPU, with optional GPU;
* **adaptive camera-view selection**: how few views can reach a given accuracy.

## Current status: Phase 5 complete

| Component | Status |
|---|---|
| Phase 0: layout, pinned environment, CI, CPU Dockerfile, configs, seeded RNG | done |
| Phase 0: deterministic synthetic dataset generator + schema + I/O, visualisation, timing | done |
| Phase 1: camera model (pinhole, Brown-Conrady, analytic Jacobians) | done |
| Phase 1: rotations, transforms, triangulation, epipolar geometry, PnP, RANSAC | done |
| Phase 1: noise / outlier / camera-layout experiments vs OpenCV, geometry benchmark | done |
| Phase 2: robust triangulation, bundle adjustment (dense Schur LM, robust losses), incremental SfM | done |
| Phase 2: SfM noise / outlier / BA-strategy / camera-layout experiments, intrinsics observability | done |
| Phase 3: exact renderer of textured planar scenes, SIFT/ORB features, matching, verification, tracks | done |
| Phase 3: images-to-reconstruction pipeline evaluated stage by stage against ground truth | done |
| Phase 4: rectification, two-view stereo (block matching, SGM), plane-sweep MVS, depth-map fusion | done |
| Phase 4: dense accuracy / completeness against exact depth and surfaces, with GT and SfM poses | done |
| Phase 5: PatchMatch MVS with per-pixel slanted planes, normal maps, sweep initialisation | done |
| Phase 5: paired comparison with the Phase 4 sweep, fusion with GT and SfM poses, texture study | done |
| Learning-based methods, adaptive view selection | **not started** |

Reports: [`docs/phase0_report.md`](docs/phase0_report.md), [`docs/phase1_report.md`](docs/phase1_report.md),
[`docs/phase2_report.md`](docs/phase2_report.md), [`docs/phase3_report.md`](docs/phase3_report.md), [`docs/phase4_report.md`](docs/phase4_report.md),
[`docs/phase5_report.md`](docs/phase5_report.md).
Conventions: [`docs/coordinate_conventions.md`](docs/coordinate_conventions.md).
Datasets: [`docs/datasets.md`](docs/datasets.md).

## Repository structure

```
configs/            base.yaml, synthetic.yaml, benchmark.yaml, phase1.yaml, phase2.yaml, phase3.yaml, phase4.yaml, phase5.yaml (single _base_ inheritance)
src/mv3d/
  core/             config loading, seeded RNG streams                  [Phase 0]
  datasets/         schema.py, synthetic.py, io.py [Phase 0]; rendered.py [Phase 3]
  evaluation/       timing.py, system_info.py                           [Phase 0]
  visualization/    cameras.py, observations.py, style.py               [Phase 0]
  camera/           pinhole.py, distortion.py                           [Phase 1]
  geometry/         rotations, transforms, triangulation, epipolar, pnp, ransac  [Phase 1]
  optimization/     bundle_adjustment, scipy_reference, observability       [Phase 2]
  sfm/              incremental.py [Phase 2]; pipeline.py (images -> SfM) [Phase 3]
  features/         detection.py (SIFT/ORB)                             [Phase 3]
  matching/         pairwise.py (matching, verification, tracks)        [Phase 3]
  stereo/           rectify.py, matching.py (cost volumes, SGM)        [Phase 4]
  mvs/              plane_sweep.py, planes.py, views.py, fusion.py     [Phase 4]
                    patchmatch.py (slanted-plane PatchMatch)           [Phase 5]
  neural/ selection/                                                    [later]
scripts/            inspect_environment.py, generate_synthetic_dataset.py, visualize_dataset.py
benchmarks/         benchmark_environment.py, benchmark_geometry.py
experiments/        phase1_geometry.py, phase2_sfm.py, phase3_images.py, phase4_dense.py,
                    phase5_patchmatch.py
tests/unit/         geometry, generator, I/O, config, timing tests
tests/integration/  CLI end-to-end tests (subprocess)
data/               synthetic/ calibration/ smartphone/ eth3d/ dtu/   (git-ignored)
outputs/            figures, benchmarks, environment reports          (git-ignored)
docs/               reports, conventions, datasets; theory/ interactive/ report/ reserved
app/                reserved for later phases
```

## Installation (Windows, PowerShell)

Python 3.11 is used because every optional dependency planned for later phases
(Open3D, PyTorch, PySide6, PyVista) publishes wheels for it.

```powershell
cd C:\Users\pc\Downloads\multiview-3d-reconstruction
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
# exact, tested versions:
.venv\Scripts\python -m pip install -r requirements\lock-py311.txt
.venv\Scripts\python -m pip install --no-deps -e .
```

Linux/macOS: the same commands with `python3.11` and `.venv/bin/python`.

Optional extras are declared but **not installed** in Phase 0: `viz3d` (open3d, pyvista,
plotly), `gui` (PySide6) and `torch`. On an RTX 50xx GPU (sm_120), install PyTorch
from the official index with a CUDA 12.8+ build. Do not install it through the extra.

### Docker (CPU only)

```bash
docker build -t mv3d .
docker run --rm mv3d            # runs the full test suite
```

## Reproducible execution (from the repository root)

In Git Bash, set `export PYTHONUTF8=1`. In PowerShell, set `$env:PYTHONUTF8=1`.
Use `.venv\Scripts\python` in place of `python` if the venv is not activated.

```bash
# 1. Environment report  -> outputs/environment/ (+ optional docs copy)
python scripts/inspect_environment.py --markdown docs/environment_report.md

# 2. Default dataset (seed 42, 8 cameras, 500 points, noise-free) -> data/synthetic/orbit8_box500_v1/
python scripts/generate_synthetic_dataset.py
#    Variants used in the Phase 0 report:
python scripts/generate_synthetic_dataset.py --set dataset.noise.sigma_px=0.5 \
    --set dataset.dropout.probability=0.1 --set dataset.outliers.fraction=0.05 \
    --set dataset.name=orbit8_box500_noisy_v1
python scripts/generate_synthetic_dataset.py --set dataset.scene.type=plane --set dataset.name=orbit8_plane500_v1

# 3. Figures -> outputs/figures/phase0/
python scripts/visualize_dataset.py
python scripts/visualize_dataset.py --dataset data/synthetic/orbit8_box500_noisy_v1 --prefix noisy_
python scripts/visualize_dataset.py --dataset data/synthetic/orbit8_plane500_v1 --prefix plane_

# 4. Benchmark -> outputs/benchmarks/phase0/benchmark_phase0.{json,csv}
python benchmarks/benchmark_environment.py

# 5. Phase 1 experiments (~100 s) and geometry benchmark
python experiments/phase1_geometry.py          # --quick for a smoke test
python benchmarks/benchmark_geometry.py

# Phase 2 BA / SfM experiments (~50 min; --quick for a smoke test)
python experiments/phase2_sfm.py

# Phase 3 rendered-image experiments (~25 min; --quick for a smoke test)
python experiments/phase3_images.py

# Phase 4 dense stereo / MVS experiments (~50 min; --quick for a smoke test)
python experiments/phase4_dense.py

# Phase 5 PatchMatch MVS experiments (~80 min, 2 scenes; --quick for a smoke test)
python experiments/phase5_patchmatch.py

# 6. Tests
python -m pytest                      # all (unit + integration)
python -m pytest tests/unit           # unit only
python -m pytest -m integration       # CLI end-to-end only
```

Every script has `--help`. The generator refuses to overwrite an existing dataset unless
`--overwrite` is passed. A dataset is reproducible bit-for-bit from its `config.yaml`,
and `metadata.json` stores SHA-256 checksums of every array.

## Conventions in one paragraph

Column vectors. The camera frame is X right, Y down, Z forward. Poses are
**world-to-camera**, $X_c = R_{cw} X_w + t_{cw}$, with centre $C_w = -R_{cw}^\top t_{cw}$.
Intrinsics are in pixels and the world is in metres. Pixel coordinates are zero-based
with integer values at pixel centres. Width and height are stored explicitly. Full
statement: [`docs/coordinate_conventions.md`](docs/coordinate_conventions.md).
