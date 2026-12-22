# Multi-View 3D Reconstruction: Classical Geometry and Learned Stereo

[![tests](https://github.com/SamiBoujra/multiview-3d-reconstruction/actions/workflows/tests.yml/badge.svg)](https://github.com/SamiBoujra/multiview-3d-reconstruction/actions/workflows/tests.yml)

This independent research project builds a complete pipeline from images to a metric 3D point cloud. It covers camera model, features, matching, incremental structure from motion, bundle adjustment, two-view and multi-view stereo, and depth fusion. Most of the geometry is the project's own code. Each stage is measured against **exact ground truth** from a deterministic renderer. Classical methods are compared with pretrained and fine-tuned networks under the same evaluation. The project also includes a desktop application that shows the saved results and can re-run the algorithms.

<p align="center">
  <img src="docs/figures/phase6_5/hero_orbit.gif" width="560"
       alt="Orbit around a dense point cloud: depth maps of the fine-tuned RAFT-Stereo fused over 32 views of synthetic scene 4000, with the 32 camera frustums">
  <br><sub>Actual output: depth maps from RAFT-Stereo fine-tuned in this project, fused over 32 views (true poses), synthetic scene 4000. F@5 mm = 0.922.</sub>
</p>

**Measured highlights** (details, caveats and the number of scenes and pairs are in the reports):

| | |
|---|---|
| Two-view stereo, synthetic test split (120 pairs, 640×480) | RAFT-Stereo: **0.8–1.1 %** bad-3 (missing pixels counted as errors), vs **23.5–38.7 %** for SGM / SGBM / PatchMatch |
| Real images (Middlebury 2014, 15 pairs, quarter resolution) | RAFT-Stereo 4.9–6.0 % vs classical 16.9–23.7 %. Fine-tuning on our synthetic data makes it *worse* here (EPE 0.907 → 1.053 px) |
| Dense reconstruction, 32 views, true poses (2 scenes) | F@5 mm: fine-tuned RAFT-Stereo **0.922 / 0.926**, multi-view PatchMatch 0.902 / 0.881, SGM 0.581 / 0.584. **At 2 mm PatchMatch is better** (0.72 vs 0.55) |
| Structure from motion (our pipeline) | 32 / 32 cameras registered, median rotation error **0.055°** after bundle adjustment (0.223° without) |
| Learned matching (pretrained LightGlue) | 3–14× more correct matches, but **no gain** in SfM pose accuracy |

## Pipeline

```mermaid
flowchart LR
  A[Images<br/><sub>exact renderer, seeded</sub>] --> B[Features<br/><sub>SIFT / ORB · SuperPoint*</sub>]
  B --> C[Matching<br/><sub>ratio + mutual · LightGlue*</sub>]
  C --> D[Relative pose<br/><sub>5-pt MAGSAC° + our LM</sub>]
  D --> E[Incremental SfM<br/><sub>P3P° + our LM, robust triangulation</sub>]
  E --> F[Bundle adjustment<br/><sub>our Schur-complement LM</sub>]
  F --> G[Dense depth<br/><sub>BM, SGM, plane sweep, PatchMatch · RAFT-Stereo, TinyStereo</sub>]
  G --> H[Multi-view fusion<br/><sub>our consistency check</sub>]
  H --> I[3D point cloud<br/><sub>precision / recall vs exact surfaces</sub>]
```

<sub>* pretrained networks used with the authors' weights (not trained here) · ° OpenCV hypothesis generator, followed by the project's own refinement and inlier classification.</sub>

## Desktop application: *Multi-View 3D Reconstruction Lab*

The application is built with PySide6, PyVista/VTK and Matplotlib and has nine pages: overview, camera geometry, features & matching, sparse SfM, stereo & depth, dense 3D, benchmark dashboard, robustness lab, and training & MLflow.

- **Demo mode** reads a ~24 MiB bundle of saved results. It needs no GPU, checkpoint or dataset.
- **Live mode** re-runs the project's algorithms and the trained networks.

Every number on screen is labelled **CACHED** (with its source file) or **LIVE** (with the hardware it ran on). Long jobs run in a separate process, with progress and a Cancel button.

| Stereo workspace (same pair, shared colour scales, pixel inspector) | Dense 3D (two clouds side by side, error colouring, GT surfaces, PLY export) |
|---|---|
| ![stereo page](docs/figures/phase6_5/app_05_stereo_depth.png) | ![dense page](docs/figures/phase6_5/app_06_dense_3d.png) |
| **Benchmark dashboard** (Pareto per device, exact values, CSV export) | **Sparse SfM** (with / without BA, registration replay) |
| ![dashboard page](docs/figures/phase6_5/app_07_benchmark_dashboard.png) | ![sparse page](docs/figures/phase6_5/app_04_sparse_sfm.png) |

The other five pages (overview, camera geometry, matching, robustness lab, training) are in [`docs/figures/phase6_5/`](docs/figures/phase6_5/).

## Results

**Classical vs learned two-view stereo on one test pair.** Values are the saved per-pair metrics.

![stereo comparison](docs/figures/phase6_5/stereo_comparison.png)

**Sparse vs dense: the same scene, the same estimated cameras.**

![sparse vs dense](docs/figures/phase6_5/sparse_vs_dense.png)

**Matching: four matchers on the same image pair.** Green lines are verified matches within 2 px of the exact transfer.

![matching comparison](docs/figures/phase6_5/matching_comparison.png)

### Benchmark (saved Phase 6 results)

Two-view stereo is evaluated on 120 synthetic test pairs (640×480) and on Middlebury 2014 (15 pairs, quarter resolution). bad-3 counts pixels with more than 3 px error **or** with no estimate. Latency is the median over repeats on one 640×480 pair. CPU means an i7-13650HX; GPU means an RTX 5070 Laptop. **CPU and GPU latencies are not comparable with each other.**

| Method | Views | Trained here? | bad-3 incl. missing (test) | EPE mean / median of pairs [px] | Middlebury EPE [px] | Latency CPU / GPU [s] |
|---|---|---|---|---|---|---|
| SGM, census cost (ours) | 2 | — | 32.5 % | 1.55 / 1.22 | 1.20 | 4.8 / — |
| SGM, ZNCC cost (ours) | 2 | — | 23.5 % | 4.30 / 0.79 | 2.05 | 5.4 / — |
| OpenCV SGBM | 2 | — | 38.7 % | 2.32 / 0.87 | 1.74 | 0.24 / — |
| PatchMatch (ours, Phase 5) | 2 here (4 in MVS) | — | 35.2 % | 4.19 / 1.75 | not run | 11.8 / — |
| RAFT-Stereo, pretrained | 2 | no (authors' weights) | 1.1 % | 0.235 / 0.124 | 0.907 | 15.0 / 0.35 |
| RAFT-Stereo, frozen-encoder fine-tune | 2 | **fine-tuned** | 0.8 % | 0.246 / 0.078 | 0.871 | not timed |
| RAFT-Stereo, full fine-tune | 2 | **fine-tuned** | 0.8 % | 0.264 / 0.067 | 1.053 | 14.8 / 0.35 |
| TinyStereo (ours, 495 k params) | 2 | **from scratch** | 5.8 % | 0.994 / 0.647 | 4.42 | 0.15 / 0.024 |

Dense reconstruction fuses depth from 32 views per scene, with `min_consistent = 2`. Scores are F-scores against the exact surfaces, for scenes 4000 / 4001.

| Depth source | F@2 mm, true poses | F@5 mm, true poses | F@5 mm, SfM poses |
|---|---|---|---|
| SGM census (two-view, fused) | 0.285 / 0.286 | 0.581 / 0.584 | 0.576 / 0.581 |
| PatchMatch MVS (multi-view, 4 sources) | **0.723 / 0.709** | 0.902 / 0.881 | **0.889** / 0.873 |
| RAFT-Stereo pretrained (two-view, fused) | 0.605 / 0.600 | 0.877 / 0.873 | 0.878 / 0.867 |
| RAFT-Stereo full fine-tune (two-view, fused) | 0.553 / 0.554 | **0.922 / 0.926** | 0.876 / **0.917** |
| TinyStereo (two-view, fused; Phase 6.5) | 0.035 / 0.041 | 0.202 / 0.217 | 0.195 / 0.218 |

| Accuracy vs latency | Robustness (12 pairs per level) | Training runs |
|---|---|---|
| ![pareto](docs/figures/phase6_5/pareto.png) | ![robustness](docs/figures/phase6_5/robustness.png) | ![training](docs/figures/phase6_5/training_curves.png) |

## Own implementations vs external libraries

| Implemented in this repository (NumPy / SciPy) | Used from external libraries |
|---|---|
| Pinhole + Brown-Conrady camera with analytic Jacobians; rotations; DLT and robust triangulation; 8-point and epipolar geometry; DLT PnP; RANSAC; LM pose refinement | OpenCV: SIFT / ORB detection, brute-force descriptor matching, 5-point MAGSAC essential matrix and P3P-RANSAC **hypotheses** (refined by our LM), SGBM (as a baseline), image warping |
| Incremental SfM, Schur-complement bundle adjustment with robust losses, Sim(3) alignment, intrinsics observability | PyTorch; MLflow (experiment tracking) |
| Exact renderer of textured planar scenes; synthetic stereo dataset with exact disparity, occlusion and surface-class masks; degradations | RAFT-Stereo (Princeton VL, MIT): code and pretrained weights, fetched at a pinned commit |
| Rectification, ZNCC / census block matching, SGM, plane-sweep MVS, PatchMatch MVS with slanted planes, depth fusion, dense metrics | LightGlue (CVG ETH, Apache-2.0) and SuperPoint weights (Magic Leap, **non-commercial research only**): pretrained only |
| TinyStereo network; training loop, losses, data pipeline; the desktop application | PySide6 / Qt (LGPL-3.0), PyVista / VTK (MIT / BSD), Matplotlib |

## Learned models in this project

- **Pretrained only, never trained here:** SuperPoint, LightGlue (with SIFT and SuperPoint features), RAFT-Stereo with the authors' SceneFlow and Middlebury checkpoints.
- **Fine-tuned here:** RAFT-Stereo from the SceneFlow checkpoint, 4000 steps on 600 synthetic training pairs, in two runs: feature encoder frozen (10.0 M of 11.1 M parameters trainable), and all parameters trainable. The best checkpoint is chosen by validation EPE on 60 pairs from separate scenes. Photometric augmentation, a one-cycle learning rate and mixed precision are used. Every run is logged to MLflow.
- **Trained from scratch here:** TinyStereo (495 k parameters). It has a shared encoder at 1/4 resolution, a correlation volume of 48 levels (192 px), a 2D U-Net and soft-argmax. It trained for 4000 steps in 612 s.

The test splits are built at scene level:

- `test`: unseen scenes.
- `test_geometry`: shapes and sizes outside the training ranges.
- `test_texture`: texture generators not used in training.

Details: [`docs/phase6_report.md`](docs/phase6_report.md).

## Limitations and negative results

- **Mostly synthetic evaluation.** The scenes are textured planar boxes rendered exactly. The only real data is Middlebury stereo (15 pairs, quarter resolution). No real multi-view benchmark was run: DTU and ETH3D were not used, and the ETH3D licence is unverified.
- **Fine-tuning hurts on real images and creates failures.** Full fine-tuning on our synthetic data makes Middlebury worse (EPE 0.907 → 1.053 px). It also creates large failures on repeated textures: one test pair goes from 4.1 to 17.8 px. The *mean* test EPE does not improve (0.235 → 0.264 px), even though the median per-pair error falls by 10–46 % depending on the split.
- **More matches ≠ better poses.** LightGlue matchers find 3–14× more correct matches, yet SfM rotation error does not improve: 0.066° for SIFT+LightGlue vs 0.054° for SIFT. SuperPoint+LightGlue is worse (0.117°).
- **Classical MVS stays ahead at tight tolerances.** At 2 mm, PatchMatch MVS beats every learned two-view depth fused through the same pipeline.
- **TinyStereo does not transfer to reconstruction** (F@5 mm ≈ 0.20). Its correlation volume is capped at 192 px. In 22 / 32 and 21 / 32 views of the two scenes, the required search range is wider than that (163–340 px). Its training pairs also had smaller disparities (median per-pair maximum 44 px). This is consistent with the failure, but it was not isolated by an experiment.
- **Robustness is mixed.** The pretrained RAFT-Stereo collapses at sensor noise σ = 20 DN (EPE 61 px). Fine-tuning *reduces* robustness to vertical misalignment. A 0.5° yaw calibration error biases every method equally (about 6.5 px). Conditions that were never evaluated are listed in the app's Robustness lab and are not claimed.
- **Small samples.** There are 2 scenes for dense reconstruction, 3 for the SfM study, and 12 pairs per robustness level. All timings come from one laptop.

## Quick start

Python 3.11 on Windows (PowerShell). On Linux and macOS, run the same commands with `python3.11` and `.venv/bin/python`.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements\lock-py311.txt     # core, exact versions
.venv\Scripts\python -m pip install --no-deps -e .
```

**CPU demo (no GPU, no checkpoints, no dataset).** The app reads the demo bundle in `demo/bundle/`. The bundle (about 24 MiB) is not stored in Git. Download it from the [release](https://github.com/SamiBoujra/multiview-3d-reconstruction/releases/tag/demo-bundle-v1), or build it with `scripts/build_demo_bundle.py` (see [`demo/README.md`](demo/README.md)).

```powershell
Invoke-WebRequest https://github.com/SamiBoujra/multiview-3d-reconstruction/releases/download/demo-bundle-v1/mv3d-demo-bundle-lite.zip -OutFile bundle.zip
Expand-Archive bundle.zip -DestinationPath demo     # creates demo/bundle/
```

```powershell
.venv\Scripts\python -m pip install -r requirements\gui-py311.txt      # PySide6, PyVista, VTK
.venv\Scripts\python -m mv3d.app                                        # or: mv3d-lab
```

**Live mode with GPU inference.** Live mode runs the classical algorithms on the CPU, and RAFT-Stereo, TinyStereo and LightGlue on CUDA when it is available. An RTX 50xx (sm_120) needs a CUDA 12.8+ PyTorch build.

```powershell
.venv\Scripts\python -m pip install -r requirements\neural-py311.txt --extra-index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python scripts\fetch_neural_assets.py        # RAFT-Stereo + LightGlue code at pinned commits, RAFT weights
.venv\Scripts\python scripts\prepare_neural_dataset.py     # synthetic stereo dataset (900 pairs)
.venv\Scripts\python scripts\train_stereo.py --run raft_ft_full   # or use your own checkpoints in outputs/training/
.venv\Scripts\python -m mv3d.app --mode live
```

The app disables a learned method, and says why, when PyTorch, CUDA or its checkpoint is missing.

## Reproducing the results

Every dataset is generated from a seed and a config. Every experiment writes `results.csv` and `summary.json` under `outputs/`. Every figure and table in the reports is produced by a script.

```bash
python scripts/generate_synthetic_dataset.py           # Phase 0 point/camera datasets (bit-for-bit from config.yaml)
python experiments/phase1_geometry.py                  # each experiment has --quick for a smoke test
python experiments/phase2_sfm.py
python experiments/phase3_images.py
python experiments/phase4_dense.py
python experiments/phase5_patchmatch.py
python scripts/prepare_neural_dataset.py               # Phase 6 (neural extras, GPU recommended)
python scripts/train_stereo.py --run raft_ft_frozen_encoder   # also raft_ft_full, tiny_scratch
python experiments/phase6_matching.py
python experiments/phase6_stereo.py --methods all --only accuracy --only middlebury --only robustness
python experiments/phase6_reconstruction.py
python scripts/build_demo_bundle.py --profile lite --gpu         # demo bundle (Phase 6.5)
python scripts/make_readme_assets.py --screenshots <dir>         # README figures; <dir> from: python -m mv3d.app --screenshots <dir>
```

The run times, exact commands and data downloads are given in each phase report. Middlebury must be downloaded by the user ([`docs/datasets.md`](docs/datasets.md)); its images are not redistributed.

## Tests, CI and reproducibility

- `python -m pytest`: **233 tests**. They cover unit tests of geometry, optimisation, stereo, MVS and networks, CLI integration tests, the result-loading layer, and GUI smoke tests: every page is built, and jobs are run, failed and cancelled in a worker process. The GUI tests skip automatically when PySide6 is missing.
- GitHub Actions runs the CPU suite on Ubuntu and Windows from the pinned lock file, and builds the CPU Docker image (`docker build -t mv3d . && docker run --rm mv3d`). The GUI and neural dependencies are not part of CI.
- The exact environments are `requirements/lock-py311.txt` (core), `neural-py311.txt` and `gui-py311.txt`. Seeded RNG streams are used throughout. Datasets store SHA-256 checksums. The demo bundle manifest records the source file and hash of every item it contains.

## Reports

[Phase 0](docs/phase0_report.md) (environment, synthetic data) · [Phase 1](docs/phase1_report.md) (camera model, two-view geometry) · [Phase 2](docs/phase2_report.md) (robust triangulation, bundle adjustment, SfM) · [Phase 3](docs/phase3_report.md) (rendered images, features, matching, images → SfM) · [Phase 4](docs/phase4_report.md) (rectification, SGM, plane sweep, fusion) · [Phase 5](docs/phase5_report.md) (PatchMatch MVS) · [Phase 6](docs/phase6_report.md) (learned matching, learned stereo, training, reconstruction from learned depth) · [Phase 6.5](docs/phase6_5_report.md) (audit, application, assets)

Conventions: [`docs/coordinate_conventions.md`](docs/coordinate_conventions.md). Columns are vectors, the camera frame is X right / Y down / Z forward, and poses are world-to-camera, $X_c = R X_w + t$. Datasets: [`docs/datasets.md`](docs/datasets.md).

## Repository structure

```
src/mv3d/   core, camera, geometry, optimization, sfm, features, matching, stereo, mvs, datasets,
            evaluation, visualization  (classical pipeline, Phases 0–5)
            neural/  RAFT-Stereo adapter, LightGlue wrappers, TinyStereo, training  (Phase 6, optional PyTorch)
            app/     results/ (Qt-free loading) · live/ (jobs calling the code above) · gui/ (PySide6)  (Phase 6.5)
experiments/  one script per phase    scripts/  datasets, training, assets, demo bundle    configs/  YAML per phase
tests/        unit/ + integration/    docs/     reports, figures                          demo/     demo bundle
data/ outputs/ third_party/  generated, downloaded or fetched; git-ignored
```

## Acknowledgements and licences

- **RAFT-Stereo**: Lipson, Teed, Deng, 3DV 2021. Code and weights are MIT and are fetched by `scripts/fetch_neural_assets.py`, not redistributed.
- **LightGlue**: Lindenberger, Sarlin, Pollefeys, ICCV 2023 (Apache-2.0).
- **SuperPoint**: DeTone, Malisiewicz, Rabinovich, 2018. The weights are for **non-commercial research use only** (Magic Leap) and are not included.
- **Middlebury 2014**: Scharstein et al., GCPR 2014. Used with the requested citation; the images are not redistributed.
- **Libraries**: OpenCV (Apache-2.0), NumPy, SciPy, Matplotlib, PyTorch (BSD-style), MLflow (Apache-2.0), PySide6 / Qt for Python (LGPL-3.0, used as an unmodified, dynamically linked dependency), PyVista and pyvistaqt (MIT), VTK (BSD-3-Clause).
- **This repository's own code**: [MIT](LICENSE). The licence does not cover the third-party code and weights above, which are fetched separately under their own terms.
