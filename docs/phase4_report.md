# Phase 4 report: dense reconstruction

*Date: 2026-12-15. Branch `phase-4`, built on Phase 3 (`3885e4c`). Every number in sections 1–5
was produced by `python experiments/phase4_dense.py` (configuration `configs/phase4.yaml`, 3
seeded scenes, 49.9 min on the Phase 0 laptop: i7-13650HX, CPU only). The development
measurements in section 6 are one-off runs and are labelled as such. Nothing is estimated.*

## 0. Summary

Phase 3 ended with a sparse cloud: about 3 600 points, covering 0.8 % of the observed surface
within 5 mm. Phase 4 adds dense reconstruction on the same rendered scenes. The renderer gives
exact depth for any camera, so every pixel and every fused point is scored against the truth.

| Module | Contents |
|---|---|
| `mv3d.stereo.rectify` | rectification of a calibrated pair (Fusiello et al. 2000). The baseline sets the x axis; each image keeps its own principal point (Middlebury-style disparity offset), so converging pairs stay centred. |
| `mv3d.stereo.matching` | ZNCC and census cost volumes, semi-global matching (4 or 8 paths, vectorised per column/row), winner-takes-all with parabola subpixel fit, uniqueness test and left-right check; OpenCV SGBM wrapper as reference |
| `mv3d.mvs.plane_sweep` | plane-sweep depth maps over *plane families*: fronto-parallel planes (uniform in inverse depth) plus planes parallel to dominant scene planes (Gallup et al. 2007). ZNCC cost, mean or best-k-of-n aggregation, optional SGM, threaded over planes. |
| `mv3d.mvs.planes`, `mv3d.mvs.views` | dominant planes of the sparse SfM points (sequential RANSAC + SVD refit); source views selected by triangulation angle |
| `mv3d.mvs.fusion` | multi-view geometric-consistency fusion (depth agreement and reprojection check, as in Gipuma / COLMAP); voxel downsampling |
| `mv3d.evaluation.dense` | disparity metrics (EPE, bad-τ), depth-map metrics, precision / recall / F-score of point clouds against the surface observed by ≥ 2 cameras (Tanks and Temples definition) |
| `mv3d.datasets.rendered.ground_truth_depth` | exact depth and face id for any camera, e.g. a rectified one |

The sweep ranges and the ground normal come from the sparse SfM points, never from the
ground-truth geometry.

**Main results.**
- **Two-view stereo** (parallel rigs, B = 0.2 m): my SGM with a ZNCC cost matches OpenCV SGBM.
  It has 8.0 % of estimates off by more than 2 px against 8.1 %, a median error of 0.29 px
  against 0.25 px, and a density of 0.82 against 0.84.
- **Multi-view stereo** with the 32-view ring layout: adding ground-parallel planes, whose
  orientation is estimated from SfM points to 0.017°, cuts the median depth error from 10.6 mm to
  **2.9 mm**. On the ground plane alone it falls from 17.8 mm to 2.4 mm.
- **Fusion of all 32 views:**
  - median distance to the surface: **1.1 mm**;
  - precision / recall / F-score at 5 mm: **0.86 / 0.48 / 0.62**;
  - with the Phase 3 SfM poses instead of ground-truth poses: 0.86 / 0.47 / 0.60.
- **Recall is capped by the test textures.** 47 % of surface pixels lie in uniform-colour shapes,
  where a 7×7 window has less than 4 DN of contrast.

## 1. Rectification

The checks use converging ring pairs from the first scene: projections of all face corners,
and the resampled image compared with a direct noise-free render from the rectified camera.

| Pair | angle | B [m] | doffs [px] | max row error [px] | max error of `d = fB/Z + doffs` [px] | resampling error mean / p99 [DN] | valid left |
|---|---|---|---|---|---|---|---|
| 0–1 | 22.5° | 1.56 | −370 | 0 | 1.1e-13 | 0.67 / 16.1 | 0.98 |
| 1–0 (swapped input) | 22.5° | 1.56 | −370 | 0 | 1.1e-13 | 0.67 / 16.1 | 0.98 |
| 0–2 | 45° | 3.06 | −792 | 5.7e-14 | 4.5e-13 | 0.78 / 18.1 | 0.98 |
| 0–16 | other ring | 2.15 | −558 | 5.7e-14 | 2.3e-13 | 0.64 / 14.4 | 0.79 |

The geometry is exact to rounding. The resampling
error is bilinear interpolation of an image that is already area-averaged. The swapped pair is
detected (`swapped` = 1) and gives an identical rectification.

The disparity range of neighbouring ring cameras is about 300 px (development measurement).
Two-view stereo is therefore studied on parallel rigs; the ring layout is used for MVS.

## 2. Two-view stereo

Each rig puts the right camera at the left camera's centre plus B along its x axis: 4 left
views per scene, 3 scenes, so 12 pairs per baseline, with sensor noise σ = 2 DN. The search
range runs from infinity down to 1.5 m depth (58 / 111 / 218 disparities for
B = 0.1 / 0.2 / 0.4 m). Errors are measured on non-occluded surface pixels, using exact
transfer with an occlusion test; occluded pixels are 1.6 / 3.5 / 6.9 % of the surface.

| B = 0.2 m (median of 12 pairs) | density | median error [px] | bad-1 | bad-2 | EPE [px] | median error boxes / ground [px] | time [s] |
|---|---|---|---|---|---|---|---|
| block matching, ZNCC 9×9 | 0.69 | 0.29 | 0.186 | 0.142 | 4.63 | 0.19 / 0.56 | 1.7 |
| SGM, census 7×9 (P1 8, P2 96) | 0.76 | 0.54 | 0.291 | 0.121 | 1.02 | 0.43 / 1.01 | 3.6 |
| **SGM, ZNCC 9×9** (P1 0.05, P2 0.6) | 0.82 | 0.29 | **0.146** | **0.080** | 1.44 | 0.22 / 0.48 | 3.9 |
| OpenCV SGBM (block 5, HH, 8 paths) | 0.84 | 0.25 | 0.145 | 0.081 | 0.65 | 0.18 / 0.64 | 0.16 |

- **SGM removes the gross errors of block matching.** The EPE falls from 4.6 px to 1.4 px, and
  more pixels survive the left-right check.
- **A pixel-wise census cost localises poorly.** Its median error is 0.54 px, twice that of
  ZNCC, with or without SGM. The Hamming cost is piecewise constant in subpixel shift, so a
  parabola fit has little to work with. A development check gave a subpixel error std of 0.75 px
  for census against 0.48 px for ZNCC. The robust σ_d in the next table shows the same:
  0.67 px against 0.37 px.
- **OpenCV is 24× faster** (compiled SIMD code against NumPy). Accuracy is equivalent at bad-2
  and slightly better in the median.

**Baseline and slant** (SGM-ZNCC, medians):

| B | density | bad-1 | σ_d (robust) [px] | median error, slant 0–30° | slant 60–75° | slant 75–90° |
|---|---|---|---|---|---|---|
| 0.1 m | 0.85 | 0.132 | 0.31 | 0.21 | 0.31 | 0.25 |
| 0.2 m | 0.82 | 0.146 | 0.37 | 0.21 | 0.48 | 0.44 |
| 0.4 m | 0.78 | 0.212 | 0.42 | 0.19 | 0.89 | 0.87 |

On surfaces facing the camera, the error is independent of baseline (about 0.2 px). On the
ground, seen at 60–90° slant, it grows roughly in proportion to B. The fronto-parallel window
assumption is violated in proportion to the disparity gradient, which is proportional to B.
All four methods behave the same way (`two_view_metrics.png`).

**Depth error vs the first-order prediction** σ_Z = Z² σ_d / (f B), with σ_d the robust
disparity error of each pair (`two_view_theory.png`):
- For Z < 4 m the prediction matches the measurement within a factor of 1.6.
- Doubling B reduces the depth error by about 1.4×, not 2×, because σ_d itself grows with B.
- Beyond 5 m, where the pixels are far ground at grazing angles, the measured error is about
  90 mm for every baseline, and a single global σ_d does not describe it.

Absolute two-view depth errors are centimetric: 17–39 mm at 2.5–3.5 m. This motivates the
wide-baseline multi-view setting that follows.

**Pixel locking** is measured as the mean signed error against the fractional part of the true
disparity (B = 0.2 m, |error| < 1 px). OpenCV SGBM shows the classic pull towards integer
disparities, with an amplitude of ±0.05 px: −0.04 px at fractions 0.1–0.3 and +0.06 px at 0.6.
My matchers stay smaller:
- ZNCC block matching: within ±0.02 px;
- SGM-ZNCC: −0.031 to +0.020 px;
- census SGM: −0.030 to +0.025 px, with the opposite sign pattern.

## 3. Plane-sweep depth maps

The configuration is the Phase 3 layout: 32 views, 640×480, with neighbours 22.5° apart on a
ring and the other ring at about 11° azimuth. There are 4 reference views (2 per ring), each
with 4 sources chosen by triangulation angle, in 3 scenes. The poses are ground truth. The
sweep uses 256 fronto planes (1–1.6 px steps) and 128 ground-parallel planes, a 7×7 ZNCC
window, min ZNCC 0.5 and min window std 4 DN. Errors are measured against exact depth;
"within τ" counts missing estimates as failures.

| Variant (median of 12 depth maps) | median error [mm] | ground / boxes [mm] | within 5 mm | within 20 mm | estimates > 5 cm off | density | time / view [s] |
|---|---|---|---|---|---|---|---|
| fronto, mean of 4 | 10.4 | 16.7 / 6.2 | 0.119 | 0.277 | 0.131 | 0.40 | 5.6 |
| fronto, best 2 of 4 | 10.6 | 17.8 / 6.1 | 0.146 | 0.337 | 0.164 | 0.49 | 4.7 |
| **fronto + ground, best 2 of 4** | **2.9** | **2.4 / 3.4** | **0.317** | 0.416 | 0.118 | 0.49 | 7.0 |
| fronto + ground, best 2 of 4, SGM | 3.1 | 3.0 / 3.4 | 0.322 | 0.421 | 0.104 | 0.49 | 13.7 |
| fronto + ground, SGM, fill textureless | 18.4 | 44.4 / 11.2 | 0.336 | 0.489 | 0.405 | 0.96 | 13.8 |
| fronto + ground, mean of 2 | 3.8 | 3.7 / 3.9 | 0.252 | 0.325 | 0.244 | 0.46 | 4.1 |
| fronto + ground, best 3 of 6 | 2.6 | 2.2 / 3.1 | 0.322 | 0.416 | 0.103 | 0.49 | 10.9 |

- **Scene-aligned planes are the decisive change.** The ground normal is estimated from the SfM
  points by RANSAC. It is off by 0.017° (range 0.013–0.024°) and its height by 1.5 mm; 587 of
  about 3 670 points are inliers. With it, the median error falls 3.7×, and on the ground 7×.
  The box faces improve too (6.1 → 3.4 mm). The reason was not isolated.
- **Best-k aggregation** raises density from 0.40 to 0.49 at the same accuracy: occluded
  sources stop vetoing good pixels.
- **SGM regularisation** removes some outliers (0.118 → 0.104 off by > 5 cm), doubles the
  time, and does not improve the median.
- **Filling textureless pixels with SGM labels** doubles the density, but 40 % of those
  estimates are more than 5 cm off. Within 5 mm rises by only 0.02, so it is off by default.
- **Two sources are not enough.** With a mean of 2, twice as many estimates are off by more
  than 5 cm (0.244). Six sources (best 3 of 6) are slightly more accurate than four, for 1.6×
  the time.

**What limits density.** In the rendered images, 47 % of surface pixels have a 7×7 window std
below 4 DN: 60 % on the ground and 34 % on the boxes (median over 32 views). These pixels are
the interiors of the uniform-colour shapes in the procedural textures. The measured density of
0.49 is therefore close to the ceiling of about 0.53. This is a property of the test bed and
not a matching failure (`mvs_depth_example.png`, white holes).

## 4. Fusion of all views

The variant is "fronto + ground, best 2 of 4". All 32 depth maps are fused, accepting a point
with at most 1 % relative depth difference and 1 px reprojection error, and the cloud is reduced
to 2 mm voxels. The ground-truth reference is the surface observed by at least 2 cameras:
894 986 samples at 5 mm spacing. Precision uses the exact point-to-face distance. With SfM
poses, the dense reconstruction runs entirely in the SfM frame and only the final cloud is
mapped by the Phase 3 Sim(3) alignment.

| Cloud (median of 3 scenes) | points | median distance to surface | P / R / F @ 2 mm | @ 5 mm | @ 10 mm | @ 20 mm |
|---|---|---|---|---|---|---|
| sparse SfM (Phase 3) | 3 668 | 2.0 mm | 0.51 / 0.001 / 0.002 | 0.77 / 0.008 / 0.016 | 0.89 / 0.037 / 0.071 | 0.95 / 0.142 / 0.247 |
| **dense, ground-truth poses** | 1.46 M | **1.1 mm** | 0.64 / 0.29 / 0.40 | **0.86 / 0.48 / 0.62** | 0.97 / 0.58 / 0.73 | 1.00 / 0.70 / 0.82 |
| **dense, SfM poses** | 1.44 M | 1.7 mm | 0.57 / 0.24 / 0.33 | **0.86 / 0.47 / 0.60** | 0.97 / 0.58 / 0.73 | 1.00 / 0.70 / 0.82 |

**Consistency threshold** (ground-truth poses, at 5 mm). Requiring more agreeing neighbours
trades recall for precision; requiring 1 gives the best F-score:

| agreeing neighbours | 1 | 2 | 3 |
|---|---|---|---|
| precision | 0.81 | 0.86 | 0.89 |
| recall | 0.53 | 0.48 | 0.39 |
| F-score | 0.64 | 0.62 | 0.54 |

- **Dense against sparse:** at 5 mm, recall rises from 0.008 to 0.48 (60×). The dense points
  are also more accurate (median 1.1 mm against 2.0 mm), because every pixel uses 4 sources and
  fusion averages several views.
- **SfM poses against ground-truth poses:** above 5 mm there is no difference. At 2 mm the
  F-score drops from 0.40 to 0.33, the signature of the Phase 3 pose errors (median camera
  centre error 3.1 mm).
- **Remaining errors.** The points more than 10 mm off lie along the box top edges and along
  the outer border of the ground plane (`fusion.png`, top view). A window that straddles a
  depth or background discontinuity "fattens" the foreground, a known limit of window-based
  matching.
- **Time:** sweeping 32 views takes 217 s (6.8 s per view) and fusion 4.6 s.

## 5. Figures

All figures are in `docs/figures/phase4/`.

| File | Content |
|---|---|
| `two_view_example.png` | one rig at B = 0.2 m: image, ground-truth disparity, the four methods |
| `two_view_metrics.png` | bad-1 and density against baseline; error against surface slant |
| `two_view_theory.png` | depth error against Z² σ_d / (f B); pixel locking |
| `mvs_depth_example.png` | depth maps and error maps: fronto only, + ground, + SGM |
| `mvs_variants.png` | the seven depth-map variants |
| `fusion.png` | P / R / F against τ for dense (GT and SfM poses) and sparse clouds; consistency threshold; top view of the fused cloud coloured by error |

## 6. Problems met during development (one-off measurements)

- **NaN borders break OpenCV's box filter.** The first fast plane sweep marked out-of-image
  windows with NaN. `cv2.boxFilter` uses running sums, so one NaN pixel turned 48 outputs into
  NaN instead of 9 and contaminated whole columns: reference view 16 had errors of about 1 m.
  Fixed with an explicit validity mask (nearest-neighbour warp of a ones image, eroded);
  after the fix, single-source depth maps are unbiased.
  The docstring records why.
- **Plane-sweep speed went from 21 s to 4.5 s per view** (fronto, 256 planes, 4 sources):
  - `np.partition` for the best-k selection cost 25 ms per plane; it is now an incremental
    k-smallest insertion;
  - planes run in a thread pool;
  - in the full run, adding the ground family brings it to 7.0 s.
- **Inverse spacing is wrong for ground-parallel planes.** Spacing them uniformly in 1/δ (the
  analogue of inverse depth) concentrates the planes near the camera height, so the ground is
  sampled coarsely from the low ring. The ground error was 23 mm against 2.6 mm with linear
  height spacing, so linear spacing is kept and the reason is documented in `world_plane_family`.
- **Test bugs, not in the library:**
  - the synthetic shift test first used `cv2.warpAffine` without `WARP_INVERSE_MAP`, which
    reverses the shift;
  - the integration test first asserted a fused precision above 0.7 at 10 mm without measuring
    it. The reduced setup (16 views, 45° ring spacing, f = 400 px, 48 planes) gives 0.655,
    because 10 mm is only about 1.3 px there. The assertion now checks precision at 20 mm
    (measured 0.919) and median accuracy (measured 7.1 mm).

## 7. Limitations and open points

- **Textureless regions:** 47 % of surface pixels give no estimate, and SGM filling makes them
  mostly wrong (section 3). Methods that propagate slanted-plane hypotheses (PatchMatch) or
  use coarse-to-fine matching are the standard answer. Texture designed with less uniform area
  would also change the absolute recall. Both are pending.
- **Only one extra plane family** (the ground). Box faces still use fronto-parallel planes;
  slant at depth edges and on the box sides limits them.
- **Foreground fattening** at depth discontinuities. There is no edge-aware aggregation.
- **CPU NumPy SGM is 24× slower than OpenCV's SGBM.** The plane sweep is 6.8 s per view. No GPU
  code was written, per the Phase 0 constraint against new CUDA toolchains.
- **Synthetic images:** Lambertian planes, no specularities, blur or distortion. The absolute
  numbers are optimistic; the comparisons are the result. There are 3 scenes per setting, and
  spreads are [min, max], not confidence intervals.

## 8. Reproduction and tests

```bash
python experiments/phase4_dense.py                # ~50 min; --quick for a 1-scene smoke test (~12 min)
python experiments/phase4_dense.py --figures-only # redraw from outputs/experiments/phase4
python -m pytest -q
```

New tests:
- `tests/unit/test_stereo.py` (10):
  - rectification exactness for 4 pairs, including the swapped one;
  - census bits;
  - SGM equal to a direct loop implementation of the path recursion (4 and 8 paths);
  - integer and subpixel synthetic shifts, and the left-right check;
  - census SGM and OpenCV on an integer shift;
  - argument validation.
- `tests/unit/test_mvs.py` (5):
  - plane-family geometry;
  - plane sweep with and without the ground family (half resolution);
  - fusion keeps consistent points and rejects a view that is 5 % too deep;
  - dominant planes;
  - cloud metrics and source selection.
- `tests/integration/test_phase4_cli.py` (1): the whole experiment script on a reduced
  configuration (18 s).

Full suite: **189 passed** (173 from Phases 0–3 + 16 new), about 3.5 min.

## 9. Recommendations for Phase 5

1. **PatchMatch MVS with slanted planes** (Bleyer et al. 2011; Galliani et al. / Gipuma 2015;
   Schönberger et al. / COLMAP 2016). It targets both remaining limits: slanted surfaces without
   hand-picked plane families, and propagation into weakly textured regions. Compare it against
   this plane sweep on the same metrics.
2. **Adaptive view selection** (the `selection` roadmap item): choose sources per pixel or
   region by visibility and triangulation angle, and measure the recall against time trade-off.
3. **Texture study:** vary the fraction of uniform area in the procedural textures, to separate
   method limits from test-bed limits.
4. **Real images** (a calibrated capture) remain pending and require the user's capture.
