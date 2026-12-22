# Phase 6.5 report: audit, desktop application and portfolio presentation

Branch `phase-6.5`, created from Phase 6 (`d461760`). Phase 6.5 adds no new algorithm and no new training run. It audits the Phase 0–6 results and builds a desktop application on top of them. It also produces demonstration assets, a new README and tests. The work is **uncommitted** and is awaiting approval.

Hardware for every run below: Intel i7-13650HX, NVIDIA RTX 5070 Laptop (8 GB), Windows 11, Python 3.11.9, torch 2.14.1+cu130.

## 1. Summary

| Deliverable | State |
|---|---|
| Audit of the reported numbers against the saved results | Done. Two errors were found in the Phase 6 summary table. Both are corrected, with an errata section (section 2) |
| PySide6 application "Multi-View 3D Reconstruction Lab", 9 pages, demo and live modes | Done. Tested offscreen and with the real window (section 5) |
| Live mode reproduces the saved results | Verified exactly for stereo, SfM and 32-view dense reconstruction (section 3) |
| New measurement: TinyStereo as a depth source for reconstruction | Done. F@5 mm 0.20–0.22. Diagnosis in section 4 |
| Demo bundle, CPU only, no checkpoints | 23.9 MiB "lite" profile, rebuilt by a script with a provenance manifest |
| Demonstration assets and a script that regenerates them | 17 files, 4.2 MB, in `docs/figures/phase6_5/` |
| README redesign | Done (all 17 requested items) |
| Tests | **233 passed** (222 existing + 11 new). The GUI tests skip without PySide6, so CI is unchanged |
| Default branch, licence, release | Recommendations only (section 9). Nothing was pushed, merged or published |

## 2. Audit and provenance

**Method.** Every number shown by the application and every number in the README is read from the saved experiment outputs (`outputs/experiments/phase*/results.csv`, `summary.json`, `outputs/training/*/history.json`, the MLflow database). It is never typed by hand. The table builders (`src/mv3d/app/results/tables.py`) attach a `source` string to every row, and the application shows that string as a tooltip and in a "CACHED" label under each view. The demo bundle copies these files. Its `manifest.json` stores each source path with its SHA-256. A test checks that the bundle's stereo summary is identical to the original (`test_real_bundle_summary_is_a_faithful_copy`).

**Errors found in the reports.** Both are in the summary table of `docs/phase6_report.md`. Both are now corrected inline, and an Errata section quotes the original wording. The detailed tables of that report were already correct, and no conclusion changes.

| Claim | Saved result | Cause |
|---|---|---|
| TinyStereo "bad-3 incl. missing 2.8 %" | 5.8 % on the test split (mean over 120 pairs); 5.5 % test_geometry, 5.7 % test_texture | 2.8 % is the robustness study's value at degradation level "none" (12 pairs) |
| Full fine-tuning: median per-pair error "halves on all three test splits" | −46 % test (0.124 → 0.067 px), −38 % test_geometry (0.117 → 0.072), −10 % test_texture (0.078 → 0.070) | Over-generalised from the test split |

**Claims checked and confirmed.** These include:

- The classical bad-3 range 23.5–38.7 % (SGM-ZNCC to SGBM).
- RAFT-Stereo 0.8–1.1 %.
- Middlebury: 15 pairs per method, with values equal to the report table.
- Dense F@5 0.922 / 0.926 and F@2 0.72 vs 0.55.
- SfM rotation error 0.055°.
- Matching counts.
- TinyStereo training time: 612 s ("10 min").
- Parameter counts: RAFT 11,116,176; TinyStereo 495,424. These are checked by a test against the timing study.

**Errors found in my own Phase 6.5 code during the audit, and fixed.**

- The first Middlebury table builder averaged the per-pair groups together with the pooled group. It now reads `middlebury|all`, and a unit test covers this.
- An overview card left SGM-ZNCC out of the classical range.

## 3. Reproducibility checks (Phase 6.5)

| Check | Result |
|---|---|
| Re-run of the Phase 6 reconstruction on scene 4001, four methods × two pose sources (`experiments/phase6_reconstruction.py --trials 1`, 734 s) | Identical to the saved Phase 6 rows: maximum absolute difference 0.0 over 192 non-timing metrics |
| Re-computation of the two stereo failure cases (`test/s800039_r0`, `test_geometry/s810004_r1`), 6 methods | Every EPE equals the saved value to 3 decimals (e.g. RAFT-FT full 17.804 and 19.954 px) |
| SfM re-run of scenes 4000 and 4001 with the recorded seeds | 32 / 32 registered, as saved |
| **Live mode** in the application: SGBM, RAFT-FT full and TinyStereo on `test/s800000_r0` | All five metrics of each method equal the saved per-pair row (e.g. RAFT-FT EPE 0.02666 px) |
| **Live mode**: SfM, scene 4000, with BA | 32 registered, median rotation error 0.0549°, reprojection RMS 0.4591 px, as cached |
| **Live mode**: dense reconstruction, scene 4001, RAFT-FT full, true poses, all 32 views | F@5 mm 0.9258843328778792, F@2 0.55422, 2,441,139 points, chamfer 0.008077 m. **Identical** to the saved Phase 6 record |

## 4. New measurement: TinyStereo depth fused into 3D

Phase 6 trained TinyStereo but did not use it for reconstruction. The brief asked for it "if an actual compatible reconstruction experiment is available or newly evaluated", so it was evaluated with the unchanged Phase 6 pipeline:

```
python experiments/phase6_reconstruction.py --methods tiny_scratch --out-dir outputs/experiments/phase6_5/reconstruction_tiny   # 208 s
```

| Scenes 4000 / 4001, `min_consistent = 2` | F@2 mm | F@5 mm | F@20 mm |
|---|---|---|---|
| True poses | 0.035 / 0.041 | 0.202 / 0.217 | ≈ 0.64–0.66 |
| SfM poses | 0.031 / 0.040 | 0.195 / 0.218 | ≈ 0.64–0.66 |

For comparison, fine-tuned RAFT-Stereo reaches F@5 0.922 / 0.926 in the same pipeline. The depth maps have a median error of 0.09–0.10 m, and coverage is 0.95.

**Diagnosis.** The following was measured; it does not prove the cause:

- TinyStereo's correlation volume has 48 quarter-resolution levels, so it cannot output a disparity of 192 px or more. It is built as `TinyStereo()` with `max_disp = 192`.
- The reconstruction searches each view over the disparity range of the sparse SfM points (0.5–99.5 percentile, ±16 px margin). That range is wider than 192 px in **22 / 32** views of scene 4000 and **21 / 32** views of scene 4001. The range is 163–340 px, with a mean of about 245 px.
- The training pairs had smaller disparities: the per-pair maximum disparity has a median of 44 px and a p95 of 118 px (max 293). RAFT-Stereo has no such cap.

The failure is consistent with this capacity limit. An experiment that restricts the evaluation to views within range, or that retrains with `max_disp` above 340 px, was **not** run.

## 5. The application

**Launch commands.** Demo mode, live mode, `--screenshots` and the `mv3d-lab` entry point were run in this phase. `--tab` and `--bundle` were not run directly, but they go through the same start-up code:

```powershell
.venv\Scripts\python -m pip install -r requirements\gui-py311.txt   # PySide6 6.12.1, PyVista 0.49.3, VTK 9.7.3
.venv\Scripts\python -m mv3d.app                      # demo mode (or: mv3d-lab, installed by pip install -e .)
.venv\Scripts\python -m mv3d.app --mode live          # live mode
.venv\Scripts\python -m mv3d.app --tab 6              # open a given page
.venv\Scripts\python -m mv3d.app --bundle PATH        # another bundle ($MV3D_DEMO_BUNDLE also works)
.venv\Scripts\python -m mv3d.app --screenshots DIR    # render every page to PNG and exit
```

**Architecture.**

- `mv3d.app.results` is Qt-free: the bundle loader, the method catalogue and the table builders. It is tested in CI.
- `mv3d.app.live` is Qt-free: jobs that import and call the existing `mv3d` modules and experiment scripts. They do not duplicate algorithms.
- `mv3d.app.gui` is the PySide6 interface:
  - Heavy jobs run in a separate **process** (`multiprocessing` spawn), polled by a timer. Cancel terminates the process, which is safe because jobs write nothing.
  - Light jobs (camera-geometry solvers) run in a thread pool.
  - Pages are built on first opening.
  - 3D views use PyVista/VTK (`pyvistaqt`); plots use Matplotlib.
  - Missing PyTorch, CUDA, checkpoints, LightGlue, the dataset or PyVista each disable only the affected feature, with a message.

**Cached vs live.**

- Demo mode reads only the bundle. Every view carries a "CACHED" label with its source file.
- Live mode results are labelled "LIVE" with the hardware they ran on. They appear next to the cached values in a "live vs cached" table, and they never replace them.

**Pages and what they implement.**

| Page | Content |
|---|---|
| 1 Overview | Pipeline steps (each opens its page); measured headline cards with source tooltips; real inputs, matches, disparities; the fused 3D cloud |
| 2 Camera geometry | Live solvers with adjustable focal length, baseline, distance, noise, outliers, distortion, RANSAC threshold. Shows a 3D rig with rays, image planes with epipolar lines, reprojection and triangulation errors, a distortion grid, live parameter sweeps (5 seeds per value), and the saved Phase 1/2 sweeps and layouts |
| 3 Features & matching | SIFT, ORB, SIFT+LightGlue, SuperPoint+LightGlue on the same pair. Keypoints, putative / verified / correct matches, true epipolar lines, counts, timing. Live re-run with Lowe ratio, RANSAC threshold and separation from 22.5° to 90°. A "more matches ≠ better poses" table from Phase 6 |
| 4 Sparse SfM | Point cloud with true (green) and estimated (orange) cameras. With and without BA. Colouring by surface distance, track length or reprojection error. Registration replay (play button). Error distributions, BA log, saved 3-scene study, live SfM |
| 5 Stereo & depth | Up to 4 of 10 methods on one pair. Shared colour scales and masks; error and failure maps; a pixel inspector giving disparity, depth and error. Tables: this pair by region, benchmark over all pairs, models (parameters, checkpoint size, latency, GPU memory, hardware), live vs cached, metric definitions. Live inference |
| 6 Dense 3D | Two clouds side by side, grey / error / height colouring, τ ∈ {1, 2, 5, 10, 20} mm, GT surface overlay, true and SfM cameras, PLY export. P/R/F table and P/R/F-vs-τ plot. Live reconstruction on 32 or 16 views |
| 7 Benchmark dashboard | 8 charts: Pareto per device, parameters, GPU memory, precision vs recall, synthetic vs Middlebury, the three test splits, fine-tuned vs pretrained, F vs τ. Each comes with its exact table and CSV export. Hardware, resolution and subset are written under each chart |
| 8 Robustness lab | The 8 saved degradation curves, with display-only verdicts (fine-tuning helps or hurts; whether classical beats learned). Difficult regions (textureless, repeated, occluded, discontinuities, slanted). Live degradation of any test pair. A list of conditions **not evaluated** |
| 9 Training & MLflow | Loss, training EPE, validation EPE (best checkpoint marked) and learning rate. Run summary with trainable parameters and duration, MLflow hyperparameters, dataset splits and scene distribution, and a "pretrained vs trained here" table |

**Functionality not implemented, and why.**

| Brief item | Status |
|---|---|
| Animated incremental registration from recorded states | Partial. The SfM code does not record intermediate (pre-BA) poses, so the replay shows the recorded registration order with the *final* poses. The page says so |
| Plane sweep as a stereo-tab method | Not available. Plane sweep is a multi-view method; its fused clouds appear in Dense 3D |
| PatchMatch on Middlebury; frozen-encoder fine-tune latency | Not measured in Phase 6. Shown as "not run" / "not timed" |
| TinyStereo cloud for scene 4001 | The experiment saves example clouds for its first scene only. Metrics exist for both scenes |
| Robustness to geometric outliers and baseline variation for networks; repetitive or textureless texture as controlled levels | Never evaluated. Listed as not evaluated; only the geometric-solver studies (Phases 1–2) and region statistics are shown |
| End-to-end demo video | Not made (optional). The README uses the GIF and screenshots |
| Open3D, PyQtGraph | Not used. PyVista/VTK and Matplotlib cover the needs, and avoid a second 3D stack |

## 6. Demo bundle

```
python scripts/build_demo_bundle.py --profile lite --gpu     # 23.9 MiB, 123 s -> demo/bundle
python scripts/build_demo_bundle.py --profile full --gpu --out outputs/demo_bundle_full   # 75 MiB
```

Contents of the lite bundle:

- Summaries and records of Phases 1–6.
- 5 stereo pairs (1 per test split + 2 failure cases) with 40 saved or recomputed disparity maps.
- Scenes 4000 and 4001: 4 images each, cameras, SfM with and without BA, mesh.
- 25 point clouds: 30,000 display points each, stored as uint16 coordinates on the cloud's bounding box (step < 0.05 mm) with float16 distances.
- The matching pair for all four matchers.
- The training histories and the MLflow parameters (exported; the database itself is not included).

All of it is generated by this project from synthetic scenes. It contains no Middlebury images, no third-party weights and no MLflow database. The build re-checks reproducibility as it runs (section 3) and writes the results into the manifest.

## 7. Demonstration assets

`python scripts/make_readme_assets.py --screenshots <dir of python -m mv3d.app --screenshots>` writes `docs/figures/phase6_5/` (4.2 MB):

- `hero_orbit.gif`: 36 frames, 1.2 MB.
- `sparse_vs_dense.png`, `stereo_comparison.png` (predicted vs ground truth, classical vs learned), `matching_comparison.png`, `pareto.png`, `robustness.png`, `training_curves.png`.
- `app_01…09_*.png`: screenshots of the real application at 1924×1175, downscaled to 1400 px.

Every number in their titles is read from the saved results. For example, the sparse-vs-dense title gives F@5 0.876, which equals `raft_ft_full_sfm, fscore_5mm, min_consistent=2` for scene 4000.

The screenshots were checked page by page. Layout defects found on the way were fixed: cramped stereo grids, truncated table columns, 3D views framed on the camera ring rather than the scene, identical stale captures, and overlapping Pareto labels.

## 8. Tests

```
python -m pytest            # 233 passed, 9 warnings in about 3.5 min (all warnings are third-party: Qt backend, torch.meshgrid)
```

New tests:

- `tests/unit/test_app_results.py` (Qt-free, runs in CI; 9 tests):
  - Pareto front.
  - Middlebury pooling.
  - Dense record normalisation across Phases 4–6.
  - CSV export precision.
  - Catalogue labels: every method states its number of views; LightGlue is marked pretrained.
  - Lite-cloud de-quantisation.
  - Bundle version and location errors.
  - Against the real bundle: TinyStereo bad-3 = 0.0578, the parameter counts, RAFT-FT F@5 = 0.92588…, and the summary being an identical copy. These are skipped if the bundle or outputs are absent.
- `tests/unit/test_app_gui.py` (skipped without PySide6; 2 tests):
  - The real `MainWindow` is built offscreen in demo mode, every page is built with no uncaught exception, and the status bar shows the mode.
  - `JobRunner` with real worker processes: result and progress, a failing job, and cancellation of a running job (the process is dead afterwards).
- With PySide6, PyVista and torch blocked at import, the results tests pass and the GUI tests skip. This is what the CPU CI will see.

Beyond pytest, the application was also tested:

- **The real window with VTK:** all 9 pages captured and inspected.
- **Live jobs driven through the GUI:** stereo (9.3 s), matching (22.1 s), live degradation (7.8 s), SfM (32.9 s), dense on 16 views (51 s) and 32 views.
- **Cancellation of a dense job:** the process is terminated in 0.02 s and the buttons are reset.
- **Demo mode with PyTorch and MLflow absent:** every page builds, and the status bar reports that PyTorch is not installed.

## 9. Repository presentation, licence and default branch (recommendations, nothing applied)

- **Default branch.** GitHub currently shows `phase-0`. After approval:
  1. Commit Phase 6.5 on `phase-6.5`.
  2. Create `main` at that commit.
  3. Push both.
  4. Set `main` as the default branch.

  All `phase-*` branches stay as they are.
- **Description:** "Multi-view 3D reconstruction from scratch: camera geometry, SfM, bundle adjustment, SGM/PatchMatch MVS vs fine-tuned RAFT-Stereo, measured on exact ground truth, with a PySide6 lab app."
- **Topics:** computer-vision, 3d-reconstruction, structure-from-motion, multi-view-stereo, bundle-adjustment, stereo-matching, pytorch, deep-learning, pyside6, point-cloud.
- **Licence.** The repository has **no licence file**, so by default nobody else may reuse the code. Third-party obligations:
  - RAFT-Stereo is MIT.
  - LightGlue is Apache-2.0.
  - PySide6 is LGPL-3.0, used unmodified as an installed dependency, which allows any licence for this code.
  - OpenCV is Apache-2.0.
  - SuperPoint's weights are non-commercial. They are fetched, not redistributed, and the restriction must be stated.
  - Middlebury is not redistributed.

  Recommendation: **MIT** for the project's own code, plus a NOTICE section stating that the SuperPoint weights are for non-commercial research only and are not covered. BSD-3-Clause is an equivalent alternative.
- **Demo bundle distribution** (24 MiB; the repository's history is currently 16 MiB):
  - (a) commit it, which roughly doubles the clone size;
  - (b) attach it to a GitHub release, with a download step in the README;
  - (c) document the build only (needs the full outputs).

  Recommendation: (b). It needs approval, because it is a release.

## 10. Limitations

- Everything listed in the README's "Limitations and negative results" still applies. Phase 6.5 changes no conclusion.
- Display clouds are random subsamples (30,000 points). The metrics shown are always those of the full evaluated clouds.
- Live timings depend on the machine and on cold-start effects. Live runs are labelled with their hardware and are not mixed into the benchmark charts.
- The application was tested on Windows 11 only. Linux and macOS were not tried.
- Live learned methods require the checkpoints in `outputs/training/` and the fetched third-party code.

## 11. Files

New:

- `src/mv3d/app/` (results, live, gui: 9 pages, runner, widgets, style, screenshots).
- `scripts/build_demo_bundle.py`, `scripts/make_readme_assets.py`.
- `tests/unit/test_app_results.py`, `tests/unit/test_app_gui.py`, `tests/unit/_app_jobs.py`.
- `requirements/gui-py311.txt`, `demo/README.md`, `demo/bundle/`.
- `docs/figures/phase6_5/`, this report.

Modified:

- `README.md` (rewritten); `app/README.md`.
- `docs/phase6_report.md` (errata).
- `pyproject.toml`: `gui` extra and the `mv3d-lab` entry point.
- `src/mv3d/__init__.py` (roadmap).
- `experiments/phase6_reconstruction.py`: optional `--trials`; the default behaviour is unchanged.

Outputs (git-ignored):

- `outputs/experiments/phase6_5/reconstruction_tiny/`, `reconstruction_scene4001/`.
- `outputs/demo_bundle_full/`.
- Logs `outputs/phase6_5_*.log`.

## 12. Screenshots

| | |
|---|---|
| ![overview](figures/phase6_5/app_01_overview.png) | ![geometry](figures/phase6_5/app_02_camera_geometry.png) |
| ![matching](figures/phase6_5/app_03_features_matching.png) | ![sparse](figures/phase6_5/app_04_sparse_sfm.png) |
| ![stereo](figures/phase6_5/app_05_stereo_depth.png) | ![dense](figures/phase6_5/app_06_dense_3d.png) |
| ![dashboard](figures/phase6_5/app_07_benchmark_dashboard.png) | ![robustness](figures/phase6_5/app_08_robustness_lab.png) |
| ![training](figures/phase6_5/app_09_training_mlflow.png) | |
