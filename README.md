# Robust and Computationally Efficient Multi-View 3D Reconstruction

**Geometric and learning-based approaches.** This is an independent research project.

The aim is a complete multi-view reconstruction pipeline: calibration, features and
matching, structure from motion, bundle adjustment, and dense multi-view stereo. The
project then studies four questions about that pipeline:

* **geometric accuracy** against exact (synthetic) and measured (DTU, ETH3D) ground truth;
* **robustness** to pixel noise, outlier correspondences and missing observations;
* **computational efficiency**: runtime and memory on CPU, with optional GPU;
* **adaptive camera-view selection**: how few views can reach a given accuracy.

## Current status: Phase 6 complete (under review)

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
| Phase 6: synthetic stereo dataset (900 pairs, scene-level splits, exact disparity and occlusion masks) | done |
| Phase 6: SuperPoint / SIFT + LightGlue (authors' weights) vs SIFT/ORB + ratio test, in matching and SfM | done |
| Phase 6: RAFT-Stereo (authors' weights), fine-tuned twice on our data; a small stereo network trained from scratch | done |
| Phase 6: classical vs learned stereo on synthetic splits and Middlebury; robustness; timing; reconstruction from learned depth | done |
| End-to-end learned MVS, adaptive / per-pixel view selection | **not started** |

Validated Phase 6 results (details and caveats in [`docs/phase6_report.md`](docs/phase6_report.md)):
- **Stereo:** RAFT-Stereo has 0.8–1.1 % bad-3 including missing pixels on the synthetic test split, vs 23–39 % for SGM / SGBM / PatchMatch. On Middlebury Q it has 4.9–6.0 % vs 16.9–23.7 %.
- **Fine-tuning on our synthetic data:** halves the median error but creates large failures on repeated textures, and it does not improve Middlebury.
- **Learned matching** (SIFT/SuperPoint + LightGlue): 3–14× more correct matches, but no gain in SfM pose accuracy.
- **Dense reconstruction from fine-tuned RAFT-Stereo depth (true poses):** F@5 mm 0.922 / 0.926 vs 0.902 / 0.881 for Phase 5 PatchMatch. At 2 mm, PatchMatch is better (0.72 vs 0.55).

Reports: [`docs/phase0_report.md`](docs/phase0_report.md), [`docs/phase1_report.md`](docs/phase1_report.md),
[`docs/phase2_report.md`](docs/phase2_report.md), [`docs/phase3_report.md`](docs/phase3_report.md), [`docs/phase4_report.md`](docs/phase4_report.md),
[`docs/phase5_report.md`](docs/phase5_report.md), [`docs/phase6_report.md`](docs/phase6_report.md).
Conventions: [`docs/coordinate_conventions.md`](docs/coordinate_conventions.md).
Datasets: [`docs/datasets.md`](docs/datasets.md).

## Repository structure

```
configs/            base.yaml, synthetic.yaml, benchmark.yaml, phase1.yaml … phase6.yaml (single _base_ inheritance),
                    neural_stereo.yaml, training.yaml [Phase 6]
src/mv3d/
  core/             config loading, seeded RNG streams                  [Phase 0]
  datasets/         schema.py, synthetic.py, io.py [Phase 0]; rendered.py [Phase 3];
                    stereo_synthetic.py, degradations.py [Phase 6]
  evaluation/       timing.py, system_info.py                           [Phase 0]
  visualization/    cameras.py, observations.py, style.py               [Phase 0]
  camera/           pinhole.py, distortion.py                           [Phase 1]
  geometry/         rotations, transforms, triangulation, epipolar, pnp, ransac  [Phase 1]
  optimization/     bundle_adjustment, scipy_reference, observability       [Phase 2]
  sfm/              incremental.py [Phase 2]; pipeline.py (images -> SfM) [Phase 3]
  features/         detection.py (SIFT/ORB)                             [Phase 3]
  matching/         pairwise.py (matching, verification, tracks)        [Phase 3]
  stereo/           rectify.py, matching.py (cost volumes, SGM)        [Phase 4]; reproject.py [Phase 6]
  mvs/              plane_sweep.py, planes.py, views.py, fusion.py     [Phase 4]
                    patchmatch.py (slanted-plane PatchMatch)           [Phase 5]
  neural/           features/ (LightGlue wrappers), stereo/ (RAFT-Stereo adapter, small net),
                    training/ (dataset, losses, trainer + MLflow)   [Phase 6, optional PyTorch]
  selection/                                                            [later]
scripts/            inspect_environment.py, generate_synthetic_dataset.py, visualize_dataset.py;
                    prepare_neural_dataset.py, train_stereo.py, evaluate_stereo.py, reconstruct_neural.py,
                    fetch_neural_assets.py, make_phase6_figures.py [Phase 6]
benchmarks/         benchmark_environment.py, benchmark_geometry.py
experiments/        phase1_geometry.py, phase2_sfm.py, phase3_images.py, phase4_dense.py,
                    phase5_patchmatch.py, phase6_matching.py, phase6_stereo.py, phase6_reconstruction.py
tests/unit/         geometry, generator, I/O, config, timing tests
tests/integration/  CLI end-to-end tests (subprocess)
data/               synthetic/ neural_stereo/ external/middlebury/ ...  (git-ignored)
third_party/        RAFT-Stereo, LightGlue (pinned clones + weights, git-ignored, not redistributed)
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

Optional extras: `viz3d` (open3d, pyvista, plotly), `gui` (PySide6), `torch`, and `neural`
(Phase 6). On an RTX 50xx GPU (sm_120), install PyTorch from the official index with a
CUDA 12.8+ build, not through the extra. Phase 6 versions are in `requirements/neural-py311.txt`:

```powershell
.venv\Scripts\python -m pip install -r requirements\neural-py311.txt --extra-index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python scripts\fetch_neural_assets.py   # pinned RAFT-Stereo + LightGlue code, RAFT weights
```

Licences: RAFT-Stereo is MIT; LightGlue is Apache-2.0. **SuperPoint's weights are for
non-commercial research only** (Magic Leap). None of them are committed to this repository.
The classical pipeline (Phases 0–5) does not need any of them.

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

# Phase 6 learned features / stereo / reconstruction (needs the neural extras; GPU recommended;
# full commands and run times in docs/phase6_report.md, section 17)
python scripts/prepare_neural_dataset.py
python scripts/train_stereo.py --run raft_ft_full          # also raft_ft_frozen_encoder, tiny_scratch
python experiments/phase6_matching.py
python experiments/phase6_stereo.py --methods all --only accuracy --only middlebury --only robustness
python experiments/phase6_reconstruction.py
python scripts/make_phase6_figures.py --gpu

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
