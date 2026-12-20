# Phase 5 report: PatchMatch multi-view stereo with slanted planes

*Date: 2026-12-19. Branch `phase-5`, built on Phase 4 (`bfddda8`). Every number in sections
1–5 was produced by `python experiments/phase5_patchmatch.py` (configuration
`configs/phase5.yaml`, CPU only, i7-13650HX). Two scenes were used, with seeds 4000 and 4001:
these are scenes 0 and 1 of Phase 4, so the comparison with the plane sweep is paired. The
development measurements in section 6 are one-off runs and are labelled as such. Nothing is
estimated.*

*The run was interrupted after the first scene and the second scene's depth maps, when the
session that started it ended. It was resumed with `--resume`, which keeps the saved rows and
runs only the missing studies. The depth-map example of scene 0 was recomputed; all
computations are seeded, and the recomputed values match the original run.*

## 0. Summary

Phase 4's plane sweep was limited by two things:
- **fronto-parallel windows on slanted surfaces**, solved there only for the ground, with a
  dedicated plane family;
- **textureless windows**, about 49 % of surface pixels, which it does not estimate at all.

Phase 5 replaces the fixed plane families with a plane per pixel, found by PatchMatch
(Bleyer et al. 2011; Galliani et al. "Gipuma" 2015; Schönberger et al. COLMAP 2016).

| Module | Contents |
|---|---|
| `mv3d.mvs.patchmatch` | per-pixel planes (depth + normal); homography-warped weighted ZNCC on a sparse window (19×19 px, stride 3, 49 samples), best 2 of 4 sources; red-black checkerboard propagation (8 neighbours, Gipuma pattern), random and perturbation refinement; optional bilateral weights; optional initialisation from any depth + normal map; threaded NumPy/OpenCV |
| `mv3d.evaluation.dense` | true normals from face ids; normal angular error |
| `mv3d.datasets.rendered` | optional fine texture `fine_noise_dn`; off by default, and then textures are bit-identical to Phases 3–4 (tested) |
| `experiments/phase5_patchmatch.py` | depth maps, fusion and texture studies; `--resume`, `--trials` |

**Main results** (medians over 2 scenes × 4 reference views, true poses):
- **Depth maps:** PatchMatch nearly doubles the fraction of surface pixels within 5 mm, from
  **0.32 to 0.59**. Initialised from the Phase 4 sweep and run for 4 iterations, it reaches
  **0.65**, in a third of the time of 12 random-start iterations. Density rises from 0.49 to
  0.85, while the fraction of estimates more than 5 cm off falls (0.117 → 0.069).
- **Textureless windows** (7×7 std < 4 DN), where the sweep has density 0 by construction, get
  an estimate in 70 % of cases, and half of all such pixels are within 5 mm. This is possible
  because the 19×19 window usually reaches texture.
- **Fused cloud of all 32 views**, at 5 mm:

  | | Precision | Recall | F-score |
  |---|---|---|---|
  | Plane sweep (Phase 4) | 0.868 | 0.471 | 0.611 |
  | PatchMatch from sweep, true poses | **0.951** | **0.839** | **0.892** |
  | PatchMatch from sweep, Phase 3 SfM poses | 0.945 | 0.826 | 0.881 |

  The Phase 4 sweep with SfM poses gave 0.602 on the same scenes.
- **Bilateral weighting is worse on these textures** (0.46 within 5 mm against 0.59): it
  concentrates the window on the uniform interior of a shape.
- **Texture study:** adding 8 grey levels of fine texture reduces textureless windows from
  49 % to 3 %. The sweep then rises from 0.32 to 0.68 within 5 mm and PatchMatch from 0.64 to
  0.85, so about half of the Phase 4 incompleteness was the test images. PatchMatch keeps a
  clear lead on the same images.

## 1. Method

**Hypothesis.** Each pixel has a plane `n^T X = δ` in the reference camera frame, with the
normal facing the camera. Its depth is `Z = δ / (n^T K^-1 p)`.

**Cost.** For each source, the window samples `p + o` are mapped by
`H_p = K_s (R + t n^T/δ) K_ref^-1`, bilinearly sampled, and compared by Gaussian-weighted ZNCC
(σ = half the window radius). The cost is `1 − ZNCC`. A source is unusable when a sample leaves
the image or falls behind the camera, and scores 1 when its window has less than `min_std`
(2 DN) contrast. The cost of a hypothesis is the mean of the 2 best of 4 sources, the same
sources and aggregation as the Phase 4 sweep.

**Search.** Pixels are split into a red-black checkerboard, and all pixels of one colour are
updated at once. Each tests:
- **propagation:** the planes of its 4 neighbours at distance 1 and 4 at distance 5;
- **refinement:** a random plane, and its current plane with depth and/or normal perturbed,
  with the perturbation halving every iteration.

A candidate replaces the current plane only if its cost is lower. The initial planes are
random: depth uniform in inverse depth over the sparse SfM range, normal within 80° of the
viewing ray. Alternatively, they come from the sweep's depth and plane-family normal.

**Validity.** Pixels whose reference window has less than 2 DN contrast are not optimised
(they hold no evidence). Estimates with final ZNCC < 0.5 are discarded. Ranges and the sweep
initialisation use only the SfM sparse points, never ground-truth geometry.

**Implementation.** Everything is vectorised in NumPy/OpenCV:
- `H_p (p + o)` is affine in `o`, so it is computed as a per-pixel term plus a per-offset term
  by broadcasting;
- sampling is one `cv2.remap` per source and chunk;
- the weighted sums use `einsum`;
- chunks of 4096 pixels run in a thread pool.

## 2. Depth maps

Methods are run on reference views 0, 5, 16 and 21 of scenes 0 and 1 (8 depth maps per
method), with true poses. As in Phase 4, "within τ" counts missing estimates as failures. The
sweep values are identical to Phase 4 for these views: all 80 shared metric values match
exactly.

| Method (median of 8) | within 2 mm | within 5 mm [min, max] | within 20 mm | density | > 5 cm off | median error of estimates | time / view |
|---|---|---|---|---|---|---|---|
| plane sweep, fronto + ground (Phase 4) | 0.206 | 0.317 [0.214, 0.343] | 0.416 | 0.494 | 0.117 | 2.8 mm | 7.2 s |
| PatchMatch, random init, 12 it. | 0.404 | 0.590 [0.494, 0.646] | 0.722 | 0.854 | 0.090 | 2.2 mm | 44 s |
| PatchMatch, bilateral, 12 it. | 0.283 | 0.458 [0.383, 0.537] | 0.571 | 0.676 | 0.109 | 2.7 mm | 41 s |
| **PatchMatch from sweep, 4 it.** | **0.448** | **0.648 [0.568, 0.688]** | 0.755 | 0.849 | **0.069** | **1.8 mm** | 22 s |
| PatchMatch from sweep, 12 it. | 0.447 | 0.645 [0.541, 0.686] | 0.758 | 0.853 | 0.071 | 1.9 mm | 50 s |

The times include the 7 s sweep for the initialised variants. On every one of the 8 views,
every PatchMatch variant except the bilateral one has more pixels within 5 mm than the sweep's
best view.

**By region** (medians of 8):

| | sweep | PM random | PM from sweep, 4 it. | PM from sweep, 12 it. |
|---|---|---|---|---|
| within 5 mm, ground | 0.264 | 0.413 | **0.569** | 0.499 |
| within 5 mm, boxes | 0.368 | 0.801 | 0.742 | **0.812** |
| median error of estimates, ground | 2.4 mm | 3.9 mm | **1.5 mm** | 2.4 mm |
| median error of estimates, boxes | 3.3 mm | 1.7 mm | 2.0 mm | **1.6 mm** |
| density, textureless windows | 0 | 0.705 | 0.697 | 0.704 |
| within 5 mm, textureless windows | 0 | 0.410 | **0.509** | 0.487 |
| > 5 cm off, textureless estimates | – | 0.131 | 0.079 | 0.093 |
| within 5 mm, textured windows | 0.614 | 0.753 | 0.778 | 0.785 |
| median normal error | 3.6° | 3.3° | 3.3° | **2.7°** |
| normals within 10° | 0.577 | 0.748 | 0.764 | 0.799 |
| estimates on background pixels | 0.021 | 0.065 | 0.062 | 0.065 |

- **The ground keeps the sweep's advantage only where the sweep is used.** The ground family
  uses the SfM ground plane exactly, and random-init PatchMatch is worse on the ground's
  accuracy (3.9 mm against 2.4 mm), but better on its coverage. Starting from the sweep gives
  both: 1.5 mm, and 0.57 of ground pixels within 5 mm. Longer refinement trades ground accuracy
  for box accuracy (12 iterations: ground 2.4 mm, boxes 1.6 mm).
- **On slanted box faces PatchMatch is twice as accurate** (1.6–2.0 mm against 3.3 mm), with
  about twice the coverage (0.74–0.81 within 5 mm against 0.37). This is the fronto-parallel
  limitation of Phase 4 removed.
- **Normals come for free.** PatchMatch estimates a normal per pixel, with a median error of
  2.7–3.3°. The sweep's normals are those of its two families; its 3.6° median hides a split
  between near-exact ground normals and fronto normals on the slanted box faces.
- **Background:** 6 % of the empty background pixels gets an
  estimate, against 2 % for the sweep, presumably because noise windows pass the 2 DN contrast test (not checked). They
  are inconsistent between views, and fusion removes them (section 3: fused precision rises).

**Convergence** (`convergence.png`; within 5 mm, medians of 8, iteration 0 = initial planes):

| iteration | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| random init | 0.002 | 0.037 | 0.132 | 0.233 | 0.353 | 0.528 | 0.578 | 0.588 | 0.590 |
| bilateral | 0.001 | 0.022 | 0.099 | 0.192 | 0.286 | 0.405 | 0.445 | 0.454 | 0.458 |
| from sweep | 0.312 | 0.513 | 0.574 | 0.611 | 0.648 | **0.660** | 0.655 | 0.648 | 0.645 |

Random initialisation needs about 8 iterations; started from the sweep, PatchMatch passes the
random-init plateau after 2 iterations, reaches its best at 4–6 and then drifts down by 0.015.
In development (scene 0, views 0 and 16) the peak looked like iteration 4 with a decline
afterwards. Over all 8 views it is a plateau from 4 to 12, so the fusion and texture studies
use 4 iterations for speed, not for accuracy.

## 3. Fusion of all views

All 32 depth maps are fused with the Phase 4 settings: 1 % depth agreement, 1 px reprojection,
2 mm voxels. The reference is the surface seen by ≥ 2 cameras, 894 986 samples at 5 mm
spacing. With SfM poses, everything runs in the SfM frame and the cloud is mapped by the Phase 3
Sim(3) fit. Each cell is the median of 2 scenes, with [scene 0, scene 1] where useful.

| Cloud (2 agreeing views) | points | median distance | P / R / F @ 2 mm | P / R / F @ 5 mm | P / R / F @ 10 mm | completeness median |
|---|---|---|---|---|---|---|
| sparse SfM (Phase 4 report) | 3 576 | 1.9 mm | 0.52 / 0.001 / 0.002 | 0.77 / 0.008 / 0.016 | 0.89 / 0.036 / 0.070 | – |
| plane sweep, true poses | 1.45 M | 1.0 mm | 0.66 / 0.29 / 0.40 | 0.87 / 0.47 / 0.61 [0.625, 0.596] | 0.97 / 0.57 / 0.72 | 6.2 mm |
| plane sweep, SfM poses (Phase 4 rows) | – | 1.5 mm | 0.59 / 0.25 / 0.35 | 0.86 / 0.46 / 0.60 [0.609, 0.595] | 0.97 / 0.57 / 0.72 | – |
| **PatchMatch from sweep, true poses** | 2.65 M | **0.56 mm** | **0.83 / 0.63 / 0.72** | **0.95 / 0.84 / 0.89** [0.902, 0.881] | 0.97 / 0.89 / 0.93 | **1.6 mm** |
| **PatchMatch from sweep, SfM poses** | 2.59 M | 1.1 mm | 0.74 / 0.54 / 0.62 | 0.94 / 0.83 / 0.88 [0.889, 0.873] | 0.97 / 0.89 / 0.93 | 1.9 mm |

The sparse row's point count is the median for these two scenes, and its metrics are the
means of the two scenes' Phase 4 values.

**Consistency threshold** (true poses, at 5 mm):

| agreeing neighbours | 1 | 2 | 3 |
|---|---|---|---|
| sweep: P / R / F | 0.82 / 0.52 / 0.64 | 0.87 / 0.47 / 0.61 | 0.90 / 0.38 / 0.53 |
| PatchMatch: P / R / F | 0.91 / 0.88 / 0.89 | 0.95 / 0.84 / 0.89 | 0.98 / 0.74 / 0.84 |

- **Recall is the gain:** 0.47 → 0.84 at 5 mm. Precision also rises, from 0.87 to 0.95, even
  though PatchMatch depth maps contain more gross errors on the background. The background
  estimates do not agree across views and are removed by the consistency check.
- **Accuracy:** the median distance of fused points to the surface halves (1.0 → 0.56 mm).
  With 1 vs 2 agreeing neighbours, PatchMatch's F-score is flat (0.89 / 0.89), so its
  per-view errors are rarely shared between views.
- **SfM poses** cost 0.01 of F-score at 5 mm and 0.10 at 2 mm. The Phase 3 camera errors
  (median centre error 3.1 mm in the Phase 3 report) are now the limit at fine tolerances: true-pose precision at
  2 mm is 0.83 against 0.74 with SfM poses.
- **Remaining errors.** In the top view (`fusion.png`, scene 1) they are along the box top
  edges and the outer border of the ground, as in Phase 4: windows straddling a depth or
  background discontinuity. Bilateral weighting was meant for this, but costs more than it
  gains on these textures (section 2).
- **Time:** 32 depth maps take 696 s (22 s per view) against 205 s for the sweep; fusion takes
  8.5 s against 4.3 s, because there are more points.

## 4. Texture study

The same geometry is rendered with fine texture added to every surface (std 0, 4, 8 grey
levels; Gaussian noise blurred by 1 texel, drawn over the shapes too). The sweep is compared
with PatchMatch from sweep (4 iterations) on views 0 and 16 of both scenes (4 depth maps per
cell, medians). The SfM setup of the original images is reused: the geometry is unchanged.

| fine texture [DN] | textureless windows | sweep: within 5 mm / density | PatchMatch: within 5 mm / density | PatchMatch: median normal error |
|---|---|---|---|---|
| 0 | 0.487 | 0.317 / 0.500 | **0.636** / 0.849 | 3.4° |
| 4 | 0.395 | 0.369 / 0.554 | **0.816** / 0.975 | 1.6° |
| 8 | 0.032 | 0.676 / 0.864 | **0.853** / 0.983 | 0.6° |

- **Separating the method from the test bed.** With almost no textureless windows (8 DN), the
  sweep still reaches only 0.68 within 5 mm, against 0.85 for PatchMatch. The remaining gap is
  slanted surfaces and occlusion boundaries, i.e. the method. The part of the sweep's
  shortfall that texture removes (0.32 → 0.68) was the test images.
- **PatchMatch needs much less texture.** At 4 DN the 7×7 textureless fraction is still 0.40,
  and the sweep gains little (0.32 → 0.37). PatchMatch, with its wider window, already reaches
  0.82.
- **Its accuracy also improves with texture:** median error 1.8 → 1.3 → 0.9 mm, and estimates
  more than 5 cm off 0.092 → 0.060. The sweep improves from 2.8 to 1.8 mm.

## 5. Figures

All figures are in `docs/figures/phase5/`.

| File | Content |
|---|---|
| `depth_example.png` | scene 0, view 0: depth, error and normal maps for the sweep, PatchMatch random init, and PatchMatch from sweep |
| `depth_methods.png` | the five methods: all pixels, within 5 mm by region, accuracy by region |
| `convergence.png` | within 5 mm and median error per iteration |
| `fusion.png` | precision and recall against τ; top view of the PatchMatch cloud (scene 1) coloured by distance to the surface |
| `texture.png` | textureless fraction, within 5 mm and density against added texture |

## 6. Development (one-off measurements, scene 0, reference views 0 and 16)

**Speed of the cost kernel.**
- The first version ran at 10 s per iteration (11×11 window, stride 2).
- Splitting `H_p (p + o)` into per-pixel and per-offset terms, and summing with `einsum`, gave
  the same output at 3.2 s per iteration.
- With the 49-sample window, skipping pixels whose reference window has no texture went from
  5.0 to 3.1–3.4 s per iteration. These pixels can never accept a candidate, so they were
  evaluated for nothing; the result is the same algorithm with fewer random draws.
- More threads (10 → 20) and other chunk sizes did not help: the kernel is limited by memory
  traffic.

**Window** (12 iterations, random init; within 5 mm for views 0 / 16):

| window / stride | samples | within 5 mm |
|---|---|---|
| 7 / 1 | 49 | 0.378 / 0.346 |
| 11 / 2 | 36 | 0.515 / 0.430 |
| 13 / 3 | 25 | 0.512 / 0.437 |
| 15 / 2 | 64 | 0.604 / 0.503 |
| **19 / 3** | **49** | **0.615 / 0.530** |
| 25 / 4 | 49 | 0.624 / 0.548 |

The window's extent matters, not its sample count: 7/1 and 19/3 both use 49 samples. A
slanted-plane window does not suffer the fronto-parallel distortion that limits large windows
in the sweep, and a wide window more often reaches texture. 19/3 was chosen; 25/4 adds 0.01–0.02
within 5 mm, but in that development run it had more estimates more than 5 cm off
(those values were not saved).

**Contrast threshold.** `min_std` 3 DN instead of 2 slightly lowered every depth-map metric
(view 0: 0.619 → 0.610 within 5 mm), so 2 DN was kept.

**Selection bias.** These choices (window, 4 iterations for the initialised variant, keeping
bilateral off) were made on two views that are also part of the 8-view evaluation. The margins
in sections 2–3 are much larger than the differences that drove the choices. The 4-iteration
choice is checked on all 8 views by the 12-iteration trace.

**Problems found during development:**
- **Sweep normals had the wrong orientation.** Fronto-parallel planes have `n = (0, 0, +1)`,
  which points away from the camera; all sweep normals would have scored about 180°. They are
  now oriented per pixel, which gives the same plane.
- **A unit-test bug:** a rotation about x does not tilt every normal by 10°. The test now tilts
  each normal about its own perpendicular axis.
- **The interrupted run** (see the header) led to `--resume`. A study is considered done for a
  scene only if its rows were written; rows are written after each study.

## 7. Limitations and open points

- **Two scenes** (Phase 4 had three): the user chose to stop at two because of run time. The
  spreads given are [scene 0, scene 1], not confidence intervals.
- **Cost:** PatchMatch is 3× slower per view than the sweep (22 s against 7 s for the
  initialised version, 44 s from random planes). There is no GPU code, per the Phase 0
  constraint.
- **Still unestimated:** 30 % of textureless windows and about 15 % of all surface pixels get
  no estimate, and textureless estimates are more often grossly wrong (8–13 % more than 5 cm
  off, against 6–7 % on textured windows).
- **No multi-view geometric consistency during optimisation**, as COLMAP's second pass has;
  consistency is applied only at fusion.
- **Edges:** fattening at depth discontinuities remains (fusion top view), and the bilateral
  variant that targets it is worse here.
- **Synthetic images:** Lambertian planar scenes. The absolute numbers are optimistic; the
  paired comparisons are the result.

## 8. Reproduction and tests

```bash
python experiments/phase5_patchmatch.py                 # 2 scenes, about 40 min per scene
python experiments/phase5_patchmatch.py --resume        # continue an interrupted run
python experiments/phase5_patchmatch.py --figures-only  # redraw from outputs/experiments/phase5
python -m pytest -q
```

Because of the interruption, no single wall-clock time exists for the run. The first run
covered scene 0 and scene 1's depth maps in about 57 min. The resume (scene 1 fusion and
texture study) took 33.6 min. Recorded parts per scene:
- SfM: 49–52 s;
- depth maps for fusion: 169–242 s for the sweep, and 664–737 s for each PatchMatch run.

New tests:
- `tests/unit/test_patchmatch.py` (6):
  - random normals lie in their cone and face the camera;
  - started from the true depth and normals, one iteration keeps the true planes (median error
    0, normal error 0°);
  - from random planes, 6 iterations converge (within 20 mm 0.55 against 0.06 after one);
  - argument validation;
  - true normals and the normal metric (exact 10° tilt);
  - fine texture is off by default and unchanged then.
- `tests/integration/test_phase5_cli.py` (1): the whole script on a reduced configuration,
  about 50 s.

Full suite: 196 passed (189 from Phases 0–4 + 7 new), 253 s.

## 9. Recommendations for Phase 6

1. **Geometric consistency inside PatchMatch** (COLMAP's joint photometric + geometric cost,
   using neighbouring depth maps). It targets the gross errors in textureless areas and on
   edges, and the background estimates.
2. **Adaptive view selection per pixel** (COLMAP's probabilistic selection, or ACMM's
   checkerboard voting), the project's fourth research question. The 4 sources are currently
   fixed per view.
3. **Real data** (DTU or ETH3D subsets that fit the disk, or the user's own capture): the
   first test of everything since Phase 3 on non-synthetic images.
4. **A learning-based MVS baseline** (e.g. a small pretrained MVSNet-family model on CPU or the
   RTX 5070, if a compatible PyTorch build exists), compared on the same metrics, as in the
   project's title. This needs the user's decision on installing PyTorch and downloading
   weights.
