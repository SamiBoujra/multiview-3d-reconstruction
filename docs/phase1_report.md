# Phase 1 report: camera model and multi-view geometry

*Date: 2026-12-13. Branch `phase-1`, built on the Phase 0 commit `69943a8`. Every number below
was produced by the commands in section 8 on the machine described in the Phase 0 report
(i7-13650HX, Windows 11, Python 3.11.9, NumPy 2.4.6, OpenCV 5.1.0). The runs are CPU only and nothing is estimated.*

## 0. Summary

Phase 1 implements the geometric core that later phases (SfM, bundle adjustment, view
selection) depend on. Each component is validated three ways: against exact synthetic
ground truth, against an independent implementation (OpenCV, and SciPy for quaternions),
and against analytic examples or finite differences.

| Module | Contents |
|---|---|
| `mv3d.camera.pinhole` | `Intrinsics`, `PinholeCamera`: projection, back-projection, rays, analytic Jacobians (point, pose, intrinsics, distortion), pixel-convention converters |
| `mv3d.camera.distortion` | Brown–Conrady $(k_1,k_2,p_1,p_2,k_3)$: forward map, analytic Jacobians, Newton undistortion with a convergence mask |
| `mv3d.geometry.rotations` | hat/vee, SO(3) Exp/Log (accurate near 0 and π), Hamilton quaternions $(w,x,y,z)$, geodesic error, SO(3) projection, uniform random rotations |
| `mv3d.geometry.transforms` | pose inverse, composition, relative pose, left camera-frame retraction |
| `mv3d.geometry.triangulation` | batched DLT, midpoint, Levenberg–Marquardt (LM) refinement, triangulation angle |
| `mv3d.geometry.epipolar` | normalised 8-point F/E, decomposition, cheirality, Sampson distance, 5-DOF LM refinement, robust relative-pose pipeline |
| `mv3d.geometry.pnp` | normalised DLT PnP, LM pose refinement, RANSAC PnP |
| `mv3d.geometry.ransac` | generic seeded RANSAC with adaptive termination and local refit |
| `mv3d.evaluation.metrics` | rotation, translation-direction, camera-centre and point errors |
| `mv3d.datasets.tracks` | dense (point × camera) view of an observation list |
| generator | new `multi_ring` trajectory. The default dataset's arrays are byte-identical to Phase 0. |

Tests: **140 passed** (57 from Phase 0 plus 83 new).

## 1. Validation of the camera model

| Check | Result |
|---|---|
| Projection of stored points vs stored `uv_gt` (dataset written to disk and reloaded) | max \|Δ\| = 1.1e-13 px; tolerance 1e-9 px |
| Independence from the generator | a subprocess check confirms that importing `mv3d.camera` / `mv3d.geometry` never imports `mv3d.datasets.synthetic` |
| Visibility rule (positive depth and inside the image) vs stored masks | identical for all 8 cameras |
| Hand-computed example (camera at (4,0,0)) | (420, 290) px |
| Distortion vs `cv2.projectPoints`, **each coefficient alone** plus 2 mixed sets | ≤ 1.4e-13 px (tolerance 1e-9 px). This fixes the coefficient order $(k_1,k_2,p_1,p_2,k_3)$ against OpenCV's implementation. |
| Undistortion vs truth / vs `cv2.undistortPoints` (100 iterations) | ≤ 1e-13 / ≤ 1e-10 in normalised units |
| Back-projection ∘ projection | ≤ 1e-10 m, with and without distortion |
| Jacobians vs central finite differences (point, pose, intrinsics, distortion, distortion w.r.t. $\mathbf x_n$) | within rtol 1e-6 and atol 1e-5. The expected numerical error is about 2e-7 (justified in the test file). |

### SO(3) accuracy, compared with OpenCV

$\operatorname{Exp}$ and $\operatorname{Log}$ round-trip to ≤ 1e-14 for angles from 0 to π, and
recover the angle to ≤ 1e-12 rad. This includes 1e-12 rad, π − 1e-9 rad and exactly π.

On the same inputs, `cv2.Rodrigues` (OpenCV 5.1.0) returned **zero** for a 2.2e-7 rad
rotation and was 1e-9 rad off at π − 1e-9. Both errors are negligible for photogrammetry,
but they are why rotation errors in this project are computed with our `so3_log`.

Quaternion order was checked independently: SciPy uses scalar-last order, and its matrices
match ours after reordering, to 1e-14.

## 2. Noise sweep (known geometry, no outliers)

Set-up: the default scene (500 points, 8 cameras on one ring) with σ ∈ {0, 0.1, 0.25, 0.5, 1, 2} px,
20 trials per σ (seeds 1000–1019). All methods are exact at σ = 0, as shown in the second table.

### 2.1 Triangulation with known cameras: 3D RMSE (median over 20 trials, mm)

| σ [px] | DLT | Midpoint | DLT + LM |
|---|---|---|---|
| 0.1 | 0.413 | 0.413 | 0.402 |
| 0.5 | 2.07 | 2.07 | 2.01 |
| 1.0 | 4.13 | 4.13 | 4.02 |
| 2.0 | 8.26 | 8.26 | 8.05 |

* Error is **exactly linear in σ** across the range (slope 1 in log-log), as expected from
  first-order error propagation at these small noise levels.
* DLT and midpoint agree to 3 significant figures; their curves coincide in the figure.
  LM, which minimises reprojection error and is the maximum-likelihood estimate under
  Gaussian pixel noise, is 2.6–2.9 % better.

![triangulation](figures/phase1/noise_triangulation.png)

### 2.2 PnP with known 3D points (8 cameras × 20 trials = 160 poses per σ)

| σ [px] | ours DLT | ours DLT + LM | OpenCV ITERATIVE | OpenCV SQPnP |
|---|---|---|---|---|
| | rotation [deg] / centre [mm], median | | | |
| 0 | 3.6e-14 / 3.4e-12 | 8.9e-15 / 1.3e-12 | 1.2e-14 / 1.3e-12 (max 7.3e-7 deg) | 6.4e-14 / 2.5e-11 (max 2.1e-6 deg) |
| 0.5 | 0.0429 / 3.58 | 0.0161 / 1.26 | 0.0161 / 1.26 | 0.0169 / 1.30 |
| 1.0 | 0.0865 / 7.14 | 0.0321 / 2.51 | 0.0321 / 2.51 | 0.0338 / 2.58 |
| 2.0 | 0.174 / 14.3 | 0.0643 / 5.02 | 0.0643 / 5.02 | 0.0679 / 5.25 |

* **Our DLT + LM and OpenCV ITERATIVE reach the same optimum**, identical to 3 significant
  figures at every σ. A unit test also checks agreement to within 1e-5° and 1 µm. Their curves
  coincide in the figure. This is expected, because both minimise the same reprojection error.
* The linear DLT alone is about 2.7× worse. SQPnP is about 5 % worse than the reprojection-error
  optimum.
* At σ = 0, our solvers are exact to ≤ 1e-13° in the worst case. OpenCV's worst case is 7.3e-7°
  (ITERATIVE) and 2.1e-6° (SQPnP), which is still negligible.

![pnp](figures/phase1/noise_pnp.png)

### 2.3 Two-view relative pose (4 adjacent pairs, 45° apart, × 20 trials)

| σ [px] | ours 8-pt linear | ours 8-pt + LM | OpenCV 5-pt RANSAC | OpenCV 5-pt USAC_MAGSAC |
|---|---|---|---|---|
| | rotation / translation direction [deg], median | | | |
| 0.1 | 0.0254 / 0.0283 | 0.0203 / 0.0112 | 0.403 / 0.225 | 0.0165 / 0.0104 |
| 0.5 | 0.127 / 0.141 | 0.101 / 0.0561 | 0.694 / 0.414 | 0.101 / 0.0569 |
| 1.0 | 0.255 / 0.279 | 0.201 / 0.113 | 0.793 / 0.524 | 0.199 / 0.113 |
| 2.0 | 0.516 / 0.568 | 0.403 / 0.227 | 1.62 / 0.834 | 0.401 / 0.227 |

Findings:

1. **Projecting the linear E onto the essential manifold can badly degrade it.** In one
   diagnostic (σ = 0.5 px, pair 0–1), the unprojected rank-2 E from all points kept 467 of 491
   correspondences within 1 px Sampson distance. After forcing the singular values to (1, 1, 0),
   only 224 remained. The true E keeps 463. With a narrow field of view (normalised coordinates
   within about ±0.4) the data barely constrain the singular-value ratio. The pipeline therefore
   scores RANSAC hypotheses in rank-2 form and projects only once, before decomposition.
2. **Non-linear refinement** (Sampson error over 5 DOF) **halves the translation-direction error**,
   for example 0.141 → 0.056° at σ = 0.5. Its result is the same as OpenCV's USAC_MAGSAC to within
   about 2 %. In a check run from OpenCV's starting pose, the refinement reached the same optimum
   as our pipeline (cost 1.94778e-4, identical to 6 digits).
3. **OpenCV's plain RANSAC is 4–20× less accurate here.** The error does not shrink with σ the way
   a least-squares estimate would. This is consistent with it returning the best minimal-sample
   (5-point) hypothesis without a final fit over all inliers. We have not verified that from
   OpenCV's documentation or code. Variants that include local optimisation (USAC_ACCURATE: 0.111°;
   USAC_MAGSAC: 0.090° in a 20-run side check) do not show the gap. **Practical rule for later
   phases:** never use a RANSAC model without a final refit over its inliers.

![relative pose](figures/phase1/noise_relative_pose.png)

## 3. Outlier sweep (σ = 0.5 px, uniform outliers ≥ 20 px from truth)

Outlier fraction is the fraction of all observations. For two views, a correspondence is an
outlier when either of its two observations is, so the pair outlier rate is higher:
1 − (1 − f)² = 36 % at f = 0.2. Setup: 10 trials, PnP on cameras 0 and 4, relative pose on pairs
0–1 and 4–5. Thresholds are 2 px reprojection error (PnP) and 2 px Sampson distance (relative pose),
with confidence 0.999 and an iteration cap of 10,000.

| f | PnP centre [mm]: non-robust / ours RANSAC / OpenCV RANSAC | Rel. pose rotation [deg]: non-robust / ours RANSAC / OpenCV RANSAC / OpenCV MAGSAC | Our iterations, PnP / E (median) | Our E-RANSAC time (median) |
|---|---|---|---|---|
| 0 | 1.12 / 1.14 / 1.18 | 0.089 / 0.089 / 0.73 / 0.090 | 14 / 6 | 28 ms |
| 0.1 | 486 / 1.25 / 1.19 | 42.1 / 0.086 / 0.74 / 0.74 | 27 / 48 | 32 ms |
| 0.2 | 1050 (3 of 20 failed) / 1.50 / 1.50 | 42.7 / 0.102 / 1.26 / 0.96 | 68 / 321 | 62 ms |
| 0.3 | 1930 (8 of 20 failed) / 1.52 / 1.54 | 42.8 / 0.201 / 1.27 / 0.73 | 144 / 3130 | about 0.4 s |
| 0.4 | 3060 (5 of 20 failed) / 1.53 / 1.48 | 43.3 / 0.127 / 1.19 / 1.48 | 423 / **10,000 (cap)** | about 1.2 s |

* **Robust PnP:** both RANSAC implementations keep millimetre accuracy up to 40 % outliers, with
  inlier precision 1.000 and recall ≥ 0.996. The non-robust solution breaks at 10 %; at higher
  fractions DLT sometimes fails outright ("failed").
* **Robust relative pose:** our pipeline stays at 0.09–0.20° rotation error, with inlier precision
  ≥ 0.98 and recall 1.0. Both OpenCV variants report similar inlier precision (≥ 0.97) but have
  0.7–1.5° median rotation error once outliers are present. For plain RANSAC this matches the
  noise-only result. For MAGSAC (default parameters, threshold 2 px) we did not investigate the cause.
* **Cost of the 8-point sampler:** the number of iterations needed grows as $w^{-8}$. At f = 0.4
  (pair inlier ratio 0.36) our E-RANSAC hits the 10,000 cap. It still succeeds, but takes about
  1.2 s against 0.15 s for OpenCV's 5-point sampler. A minimal 5-point solver would reduce the
  required iterations by about $0.36^{-3} \approx 21\times$.
* **Triangulation without outlier rejection** degrades from 1.75 mm (median point error) to
  0.12 m at f = 0.1. Robust track handling is therefore required before SfM.

![outliers](figures/phase1/outlier_sweep.png)

## 4. Camera-layout study (triangulation with known cameras, σ = 0.5 px, 20 trials)

| Layout | Cameras | Point RMSE [mm] | x / y / z RMSE [mm] |
|---|---|---|---|
| single ring, h = 1.5 m | 8 | 2.01 | 1.23 / 1.22 / 1.01 |
| single ring, h = 1.5 m | 16 | 1.41 | 0.87 / 0.86 / 0.71 |
| two rings, h = 0.5 m and 2.5 m | 16 | 1.44 | 0.88 / 0.88 / 0.71 |

* Doubling the number of cameras reduces error by 1.42×, which matches the $\sqrt 2$ expected
  from averaging independent observations.
* **Phase 0 limitation 3 is refuted for triangulation.** I had assumed a single ring would weaken
  vertical accuracy. In fact the vertical (z) error is the *smallest* component, and a second ring
  gives no gain (1.44 vs 1.41 mm). The single-ring layout may still matter for pose estimation
  and bundle adjustment in later phases; that remains untested.

![layout](figures/phase1/trajectory_axes.png)

## 5. Runtime (`benchmarks/benchmark_geometry.py`, 3 warm-up + 20 runs, median)

| Operation | ours | OpenCV |
|---|---|---|
| Project 100k points, no distortion / with distortion | 7.0 / 10.9 ms | 23.6 / 23.4 ms |
| Projection + Jacobians, 10k points | 3.5 ms | 2.2 ms (`projectPoints` always computes its Jacobian) |
| Undistort 100k points | 50.8 ms (Newton to 1e-14) | 5.5 ms (default: 5 fixed-point iterations, less accurate) |
| Triangulate 500 points × 8 views: DLT / midpoint / DLT + LM | 2.1 / 1.6 / 41.6 ms | – |
| Triangulate, two views, 491 points | 1.9 ms | 0.31 ms |
| PnP, 496 points: DLT / DLT + LM | 0.41 / 3.6 ms | ITERATIVE 0.30 ms, SQPnP 0.020 ms |
| PnP RANSAC, 20 % outliers | 15.7 ms | 0.94 ms |
| Fundamental 8-point, 491 points | 0.14 ms | 0.036 ms |
| Relative pose 8-pt + LM / RANSAC at 20 % outliers | 23.7 / 55.7 ms | 5-pt RANSAC 12.0 ms |

Our NumPy code is 1–80× slower than OpenCV's C++ except for plain projection. That is acceptable
for research code and not yet the efficiency target. The main costs are:
- the finite-difference Jacobian in relative-pose LM (10 residual evaluations per iteration);
- Python-level LM loops;
- 8-point instead of 5-point RANSAC samples.

## 6. Problems encountered and resolutions

| Problem | Resolution |
|---|---|
| `so3_log` computed the angle with `arccos`, which loses about half its digits near 0 (about 2e-4 relative error at 1e-6 rad). | Switched to `atan2(‖v‖, cos θ)`; tests cover angles from 1e-12 rad to π. |
| The projected 8-point E fitted the data much worse than the unprojected one (section 2.3). | Hypotheses are scored in rank-2 form, projection happens once, then LM refinement follows. |
| RANSAC stopped after 1 iteration: with a tiny inlier ratio, 1 − w⁸ rounded to 1 and the iteration estimate became −∞. | `log1p`, plus a regression test. |
| Speed-up attempt: a thin SVD made PnP-DLT 22× faster, but **broke minimal samples**. An 8×9 system's null vector exists only in the full V. The test suite caught it (RANSAC degraded, 1.28 s). | Thin SVD only when rows ≥ unknowns; 2 regression tests for minimal samples. Re-running all experiments after the fix changed **no accuracy metric** (≤ 1e-6 relative). |
| OpenCV plain RANSAC looked worse than our linear solver. | Investigated rather than reported at face value. OpenCV's local-optimisation variants (USAC) match our refined result, so OpenCV RANSAC and MAGSAC are both kept as references. |

## 7. Limitations

1. The **8-point sampler** is not minimal, so RANSAC cost explodes at high outlier rates (section 3).
   A 5-point solver (Nistér) is not implemented.
2. **LM uses dense, per-point or per-pose solves** written in Python and NumPy. This is not bundle
   adjustment: intrinsics are fixed and points and poses are never optimised jointly.
3. **Relative-pose refinement uses a numerical Jacobian** (central differences). It is accurate
   enough for optimisation, but slow.
4. **Triangulation is not robust**: no per-observation outlier rejection, cheirality filtering or
   triangulation-angle threshold is applied in the experiments.
5. **The synthetic data has limits**: uniform outliers (real mismatches are structured), Gaussian
   isotropic noise, no occlusion, no distortion in the stored datasets (distortion is tested only
   through OpenCV), and the same intrinsics for every camera.
6. **The OpenCV comparisons use default parameters.** The MAGSAC accuracy drop under outliers was
   observed but not explained.
7. **Benchmark conditions** are a laptop without power or thermal control (about 10 % run-to-run variation).

## 8. Reproduction

```bash
python -m pytest                                   # 140 tests
python experiments/phase1_geometry.py              # ~100 s; outputs/experiments/phase1/{results.csv,summary.json}
                                                   #         + outputs/figures/phase1/*.png
python benchmarks/benchmark_geometry.py            # outputs/benchmarks/phase1/benchmark_phase1.{json,csv}
```

Configuration: `configs/phase1.yaml`. Trial k uses seed 1000 + k. RANSAC randomness comes from
named streams of that seed, and OpenCV's generator is reset with `cv2.setRNGSeed` before each call.

## 9. Recommendations for Phase 2

1. **Incremental SfM on synthetic data**, using this phase's components:
   two-view initialisation → robust triangulation → PnP registration → track management.
   Evaluate camera poses after a similarity alignment (Umeyama), because scale and gauge are
   unobservable.
2. **Sparse bundle adjustment** with the existing analytic Jacobians: Schur complement on points,
   SciPy sparse solvers, robust Huber or Cauchy loss. Include intrinsics as an option.
3. **Robust triangulation:** cheirality filtering, a minimum triangulation angle, and per-observation
   rejection with a reprojection threshold.
4. **Performance:** an analytic Jacobian for relative pose, vectorised LM, and a minimal 5-point
   solver (or OpenCV's 5-point as the hypothesis generator).
5. **First real data:** smartphone checkerboard calibration with the Phase 1 camera model,
   compared against `cv2.calibrateCamera`.
