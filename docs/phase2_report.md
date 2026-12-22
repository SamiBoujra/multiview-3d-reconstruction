# Phase 2 report: bundle adjustment and incremental structure from motion

*Date: 2026-12-13. Branch `phase-2`, built on Phase 1 (`04d52eb`). Every number below was
produced by `python experiments/phase2_sfm.py` (configuration `configs/phase2.yaml`, 10 seeded
trials per setting, 50 min on the Phase 0 laptop, CPU only). Nothing is estimated.*

## 0. Summary

Phase 2 turns the Phase 1 geometry into a full reconstruction pipeline. Given only intrinsics
and 2D tracks, it recovers camera poses and 3D points, and every component is checked against
the synthetic ground truth.

| Module | Contents |
|---|---|
| `mv3d.optimization.bundle_adjustment` | Levenberg–Marquardt BA with a Schur complement on the points (dense reduced camera system); squared, Huber and Cauchy losses (IRLS); explicit gauge fixing (1 fixed camera + 1 scale-fixed camera); optional shared intrinsics `(fx, fy, cx, cy)` |
| `mv3d.optimization.scipy_reference` | independent BA built on `scipy.optimize.least_squares` (absolute rotation vectors, finite-difference sparse Jacobian), used only for validation |
| `mv3d.optimization.observability` | rank of the full BA Jacobian (null-space dimension), i.e. which parameters the images determine |
| `mv3d.geometry.triangulation.triangulate_robust` | per-track outlier rejection: exhaustive pairwise hypotheses (deterministic), cheirality, minimum ray angle, DLT + LM |
| `mv3d.sfm.incremental` | initial pair (8-point RANSAC + Sampson LM), PnP-RANSAC registration, robust triangulation **with retriangulation**, BA after every registration / only at the end / never, reprojection filtering |
| `mv3d.evaluation.alignment`, `.reconstruction` | Umeyama Sim(3) alignment; pose, point, completeness, outlier-contamination and inlier-recall metrics |

**Tests: 162 passed** (140 from Phases 0–1 plus 22 new; full suite 64 s).

**Main results.** At σ = 0.5 px, with no outliers, SfM recovers 8 cameras to a median of
**0.019°** and **1.25 mm**, and 500 points to an RMSE of **2.17 mm**. That is 6 % above
triangulation with the true cameras, and **identical** (gap 0.002 mm) to the same cost function
minimised from the ground truth. With up to 40 % outliers every camera is still registered with
a median rotation error of 0.025° or less. A Jacobian rank analysis shows that a **single
circular orbit cannot self-calibrate** the intrinsics (2 extra null directions), while two rings can.

## 1. Bundle adjustment validation

Set-up: the default scene (8 cameras, 500 points; 3 935–3 968 observations depending on the trial). Each trial starts from
the ground truth with all poses except camera 0 perturbed (0.01 rad, 5 cm) and all points
perturbed (3 cm). Ten trials per σ.

| σ [px] | cost / (σ² · dof) median [min, max] | SciPy vs ours, relative cost difference (max) | ours: iterations / time | SciPy: function evaluations / time | point RMSE: BA / true cameras |
|---|---|---|---|---|---|
| 0.25 | 1.004 [0.972, 1.026] | 1.5e-11 | 6 / 257 ms | 9 / 241 ms | 1.04 / 1.02 mm |
| 0.5 | 1.004 [0.972, 1.026] | 1.6e-11 | 6 / 268 ms | 8.5 / 254 ms | 2.08 / 2.04 mm |
| 1.0 | 1.004 [0.972, 1.026] | 1.6e-11 | 6 / 256 ms | 8.5 / 249 ms | 4.16 / 4.08 mm |

* **Chi-square check.** At the maximum-likelihood solution, the expected cost is
  σ²·dof with dof = 2M − (6C + 3N − 7), computed per trial (6 329 in trial 0). The ratio is 1.004 (range 0.97–1.03).
  The expected spread is √(2/dof) = 1.8 %, so the solver reaches the statistical optimum.
  The ratio is identical across σ because each σ uses the same noise draws, scaled.
* **Independent solver.** SciPy's trust-region solver shares nothing with ours except the
  projection, yet reaches the same cost to about 1e-11. Run times are similar at this size.
  Ours uses analytic Jacobians and a 48 × 48 reduced system; SciPy uses finite differences
  with a sparse pattern.
* **Gauge.** In the noise-free tests the fixed camera stays bit-identical, |t| of the
  scale camera is preserved to 1e-14, and the aligned result matches the truth to 1e-8 m.
* **Unknown poses cost little.** Estimating the 8 poses jointly raises point RMSE by only
  2 % over triangulation with the true poses.

## 2. Incremental SfM vs pixel noise (no outliers)

The SfM thresholds follow the noise level: max(2 px, 4σ) for RANSAC, triangulation and
filtering, and a Cauchy scale of max(1 px, 2σ). The pipeline is told σ, as a practitioner
would set it. Errors are measured after Umeyama alignment of the camera centres.

| σ [px] | registered | rotation, median / max [deg] | centre, median [mm] | points RMSE [mm] | same-cost BA from GT [mm] | gap SfM ↔ GT-started [mm] | true cameras [mm] | reprojection RMS [px] | time [s] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 8/8 | 8.8e-15 / 3.9e-14 | 2.6e-12 | 1.1e-12 | 5.2e-13 | 1.2e-12 | 1.2e-13 | 5.1e-14 | 0.28 |
| 0.25 | 8/8 | 0.0092 / 0.018 | 0.62 | 1.05 | 1.05 | 0.0001 | 1.02 | 0.225 | 1.18 |
| 0.5 | 8/8 | 0.0188 / 0.036 | 1.25 | 2.17 | 2.17 | 0.0018 | 2.04 | 0.452 | 2.89 |
| 1.0 | 8/8 | 0.0375 / 0.072 | 2.51 | 4.34 | 4.34 | 0.0036 | 4.08 | 0.904 | 2.83 |
| 2.0 | 8/8 | 0.0748 / 0.144 | 5.01 | 8.68 | 8.68 | 0.0072 | 8.16 | 1.81 | 2.73 |

* **Exact without noise.** Every error is at rounding level (≤ 4e-14°, ≤ 3e-12 m).
* **Errors are linear in σ.** Every column doubles when σ doubles.
* **SfM reaches the optimum of its own cost.** A BA of the *same* robust cost on the *same*
  observations, started from the ground truth, lands 0.0018 mm away at σ = 0.5. That is
  1/1 200 of the error, so the incremental pipeline does not get stuck in a worse local minimum.
* **The remaining 6 % gap to the true-camera bound** is the price of the unknown poses (2 %,
  section 1) plus the Cauchy loss's efficiency loss on Gaussian noise (about 4 %, section 3).
* The reprojection RMS is 0.90σ per coordinate, as expected: residuals of a fitted model are
  smaller than the noise by the factor √(dof / 2M).

![sfm noise](figures/phase2/sfm_noise.png)

## 3. Incremental SfM vs outliers (σ = 0.5 px, thresholds 2 px)

"Outlier fraction" is the fraction of all observations replaced by uniform random pixels at
least 20 px from the truth. The table gives medians over 10 trials, except gross errors (mean
per trial). Every variant registered **all 8 cameras in every trial**.

| f | loss | rotation [deg] | centre [mm] | point error, median [mm] | points > 5 cm (mean) | outlier contamination | inlier recall | time [s] |
|---|---|---|---|---|---|---|---|---|
| 0 | squared | 0.0176 | 1.20 | 1.85 | 0 | 0 | 1.000 | 1.5 |
| 0 | Huber | 0.0185 | 1.24 | 1.85 | 0 | 0 | 1.000 | 2.0 |
| 0 | Cauchy | 0.0188 | 1.25 | 1.94 | 0 | 0 | 0.999 | 2.8 |
| 0.2 | squared | 0.0207 | 1.37 | 2.08 | 0.3 | 1.6e-4 | 1.000 | 4.1 |
| 0.2 | Huber | 0.0191 | 1.35 | 2.11 | 0.2 | 9.5e-5 | 1.000 | 5.2 |
| 0.2 | Cauchy | 0.0192 | 1.35 | 2.19 | 0.2 | 9.5e-5 | 1.000 | 5.2 |
| 0.3 | squared | 0.0212 | 1.40 | 2.30 | 0.6 | 2.9e-4 | 1.000 | 8.7 |
| 0.3 | Cauchy | 0.0233 | 1.41 | 2.38 | 0.5 | 2.5e-4 | 0.999 | 9.4 |
| 0.4 | squared | 0.0249 | 1.79 | 2.47 | 4.2 | 2.9e-3 | 0.998 | 21.1 |
| 0.4 | Huber | 0.0238 | 1.76 | 2.51 | 3.7 | 2.5e-3 | 0.998 | 22.7 |
| 0.4 | Cauchy | 0.0248 | 1.70 | 2.56 | 2.9 | 2.0e-3 | 0.998 | 24.3 |

The rows for f = 0.1 and Huber at 0.3 follow the same pattern and are in `summary.json`.

**Variant: Cauchy loss, final points must have ≥ 3 inlier views** (`triangulation.min_views: 3`):

| f | rotation [deg] | centre [mm] | point error, median [mm] | point RMSE, median (max) [mm] | points > 5 cm | outlier contamination | completeness (vs. 2 views) | time [s] |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0188 | 1.25 | 1.94 | 2.17 (2.36) | 0 | 0 | 1.000 (1.000) | 3.3 |
| 0.1 | 0.0212 | 1.29 | 2.03 | 2.34 (2.54) | 0 | 0 | 1.000 (1.000) | 4.0 |
| 0.2 | 0.0193 | 1.35 | 2.19 | 2.55 (2.81) | 0 | 0 | 0.998 (1.000) | 5.9 |
| 0.3 | 0.0240 | 1.42 | 2.38 | 2.81 (2.99) | 0 | 0 | 0.988 (0.998) | 10.7 |
| 0.4 | 0.0234 | 1.65 | 2.52 | 2.96 (3.32) | 0 | 0 | 0.943 (0.992) | 24.1 |

Requiring a third view removes **every** gross point and every outlier observation in all 50
trials. The point RMSE becomes meaningful again (≤ 3.3 mm even at 40 %), at the cost of
completeness: 5.7 % of the points are lost at 40 % outliers.

Findings:

1. **Outliers are removed before BA sees them.** Robust triangulation, PnP-RANSAC and
   reprojection filtering leave at most 0.3 % outlier observations even at 40 %. Because of
   that, the BA loss barely matters. On clean data the squared loss is the most accurate
   (1.85 vs 1.94 mm for Cauchy), as expected of the ML estimator, and 2× faster. Cauchy
   produces the fewest gross points at 40 % (2.9 vs 4.2).
2. **The remaining failures are 2-view tracks.** A point whose only consistent observations
   are two outliers that happen to satisfy the epipolar constraint (within 2 px) cannot be
   distinguished from a true 2-view point. Such points are rare: a mean of 0.2–0.6 per 500
   points up to 30 % outliers, but each is off by decimetres to metres. This is why the RMSE
   (138 mm median at 40 %) is not a useful summary here, and medians plus gross-error counts
   are reported instead. Requiring ≥ 3 views (variant table above) eliminates them.
3. **Retriangulation was essential** (section 6): without it, early 2-view points built
   partly from outliers survived (point RMSE 108 mm at 20 % in the diagnostic run; 2.5 mm with it).
4. **Run time grows with the outlier fraction** (1.5 → 21–24 s) because of the 8-point
   RANSAC (Phase 1 limitation) and PnP-RANSAC iterations, not BA. BA time is flat at
   0.4–1.8 s.

![sfm outliers](figures/phase2/sfm_outliers.png)

## 4. When to run bundle adjustment (σ = 0.5 px, 20 % outliers)

| Strategy | rotation, median / max [deg] | centre [mm] | point error, median [mm] | reprojection RMS [px] | BA time / total [s] |
|---|---|---|---|---|---|
| no BA | 0.061 / 0.180 | 5.40 | 4.43 | 0.602 | 0 / 5.46 |
| final BA only | 0.0197 / 0.038 | 1.38 | 2.19 | 0.440 | 0.54 / 5.79 |
| BA after every registration | 0.0192 / 0.038 | 1.35 | 2.19 | 0.440 | 1.81 / 5.67 |

* **Without BA**, errors accumulate along the registration chain: rotation errors are 3× and
  centre errors 4× larger, and the maximum rotation error grows to 0.18°.
* **With 8 cameras on a ring, one final BA recovers everything.** Final-only and every-step BA
  agree to 2 %. Running BA after every registration costs 3.3× more BA time, but the total time
  is the same: better intermediate points make PnP-RANSAC cheaper. Drift is mild in this short,
  closed-loop sequence; longer sequences would need testing before generalising.

![ba strategy](figures/phase2/ba_strategy.png)

## 5. Camera layout and self-calibration (σ = 0.5 px)

### 5.1 Calibrated SfM

| Layout | rotation [deg] | centre [mm] | point RMSE: SfM / true cameras [mm] | time [s] |
|---|---|---|---|---|
| single ring, 8 cameras | 0.0188 | 1.25 | 2.17 / 2.04 | 3.3 |
| single ring, 16 cameras | 0.0165 | 1.21 | 1.53 / 1.43 | 12.2 |
| two rings, 16 cameras | 0.0181 | 1.26 | 1.55 / 1.44 | 11.3 |

With known intrinsics, a second ring gives no gain for SfM either, confirming the Phase 1
triangulation result.

### 5.2 Intrinsics: local observability and self-calibration

**Observability.** The null space of the full BA Jacobian at the ground truth (100 points)
contains only directions the images cannot determine:

| Layout | null-space dim, poses + points | null-space dim, + shared intrinsics | intrinsics in the null space |
|---|---|---|---|
| single ring, 8 | 7 | **9** | fx, fy, cy (cx: 2e-14, i.e. observable) |
| single ring, 16 | 7 | **9** | fx, fy, cy |
| two rings, 16 | 7 | **7** | none (≤ 1e-12) |

**Self-calibration.** BA started from the SfM result with wrong intrinsics (fx +2 %, fy −1 %,
cx +3 px, cy −2 px) and refining all four:

| Layout | \|fx error\| median (max) [px] | \|fy error\| | \|cx error\| | \|cy error\| |
|---|---|---|---|---|
| single ring, 8 | 10.7 (39) | **193 (298)** | 0.09 (0.5) | **51 (100)** |
| single ring, 16 | 11.4 (45) | **144 (406)** | 0.19 (0.4) | **50 (94)** |
| two rings, 16 | 0.19 (1.1) | 0.10 (1.3) | 0.13 (0.3) | 0.35 (2.5) |

**Finding.** A single circular orbit with constant elevation, every camera looking at the same
point, is a *critical configuration* for self-calibration. Two directions combining fx, fy, cy
and the poses leave the cost unchanged, so the noise drives the estimate far along them (fy off
by up to 400 px with the cost still at its noise level). Only cx is fixed, by the left–right
symmetry of the orbit. Adding a second ring at a different height removes both directions.

This agrees with the known theory of critical motion sequences for self-calibration (circular
and planar motions are among them; Sturm, CVPR 1997). That reference is recalled from the
literature and was not re-read for this report. The practical rule for later phases: **use
pre-calibrated intrinsics, or capture at two or more heights, when intrinsics must be refined.**

![layouts](figures/phase2/layouts.png)

## 6. Problems found during development, and fixes

| Problem | Evidence | Resolution |
|---|---|---|
| 2-view points with one outlier survived the whole reconstruction (point RMSE 108 mm at 20 % outliers while cameras were fine) | point 79: 8 observations, 1 outlier, yet the reconstruction used 2, one of them the outlier | **Retriangulation**: a point is re-triangulated whenever new cameras add observations, and replaced if the new solution has more inliers. Result: 2.49 mm, 0 outliers used. |
| Fixed 2 px thresholds at σ = 2 px kept only about 40 % of the good observations, and even the GT-started BA degraded (25 mm instead of about 8.5 mm) | Rayleigh distribution: P(\|e\| ≤ σ) = 39 % | thresholds = max(2 px, 4σ) and Cauchy scale = max(1 px, 2σ) (`noise_adaptive` in the config) |
| Cauchy BA took 17–50 iterations per call (squared: 1–4) | IRLS converges linearly | `ftol` 1e-10 → 1e-6. Accuracy changed only in the 4th significant digit (3 seeds); BA time ÷ 2.4 |
| `min_views = 3` rejected every point while only 2 cameras were registered, so SfM stopped after the initial pair | first full run: 2/8 cameras registered | `min_views` is enforced only on the final reconstruction; regression test added. A full re-run produced **identical** accuracy metrics for all other studies (0 differences > 1e-9). |
| A single ring gave different "converged" intrinsics from different starts | cost at 1e-23 in every case | not a bug: the configuration is critical (section 5.2) |

## 7. Limitations

1. **Known data association.** The tracks come from the generator. Outliers are wrong
   positions, never wrong track IDs, which is easier than real feature matching (Phase 3).
2. **A dense reduced camera system**: memory O((6C)²) and time O(N·(6C)²) per iteration.
   That suits up to about 50 cameras, but not large-scale SfM (that would need a sparse
   Cholesky or PCG).
3. **2-view ambiguity.** With the default `min_views = 2`, gross points from coincident outlier
   pairs remain (≤ 0.6 per 500 points up to 30 % outliers). `min_views = 3` removes all of them
   in these trials, at the cost of up to 5.7 % completeness.
4. **Robust losses use IRLS** (first-order weights, no second-order correction).
   This converges linearly; a loose `ftol` was validated on 3 seeds only.
5. **Initialisation still uses the 8-point RANSAC**, which dominates run time at high outlier
   rates.
6. **Synthetic scene**: no occlusion, no distortion, a single compact object, a short closed
   orbit (8–16 views). Drift and loop closure in long sequences were not tested.
7. **Thresholds are set from the true σ** in the noise study; an unknown σ would need estimating.
8. **Timings** come from a laptop without a controlled power state.

## 8. Reproduction

```bash
python -m pytest                              # 162 tests
python experiments/phase2_sfm.py              # ~50 min -> outputs/experiments/phase2/{results.csv,summary.json}
                                              #           + outputs/figures/phase2/*.png
python experiments/phase2_sfm.py --quick      # 2 trials per setting
python experiments/phase2_sfm.py --figures-only   # redraw figures from summary.json
```

## 9. Recommendations for Phase 3

1. **Real correspondences.** Feature detection and description (SIFT/ORB via OpenCV), matching
   with ratio test and mutual check, geometric verification, and track building with union-find.
   Evaluate on rendered or real images where ground truth exists, since data association is the
   main simplification left.
2. **Rendered images of the synthetic scene** (textured objects, known poses) to test the full
   image → reconstruction pipeline against exact ground truth.
3. **A minimal 5-point solver** (or OpenCV's as the hypothesis generator) to remove the
   outlier-rate run-time explosion.
4. **Real data.** A small calibrated multi-view dataset, or the user's own smartphone sequence
   with checkerboard calibration (`cv2.calibrateCamera` as reference), captured at two or more
   heights (section 5.2).
5. **A sparse BA solver** (`scipy.sparse` Cholesky on the reduced system) if sequences grow
   beyond about 50 views.
