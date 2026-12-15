# Phase 3 report: from images to a reconstruction

*Date: 2026-12-15. Branch `phase-3`, built on Phase 2 (`3517d79`). Every number in sections 2–5 was
produced by `python experiments/phase3_images.py` (configuration `configs/phase3.yaml`, 3 seeded
scenes per setting, 20.4 min on the Phase 0 laptop: i7-13650HX, CPU only, OpenCV 5.1.0). The
renderer and SIFT checks in section 1 are one-off measurements made during development. Their
key properties are also asserted by unit tests. Nothing is estimated.*

## 0. Summary

Phases 1–2 worked on given 2D tracks. Phase 3 produces those tracks from images. The images
are rendered from a textured synthetic scene with exact ground truth, which means every stage
can be scored separately: keypoint localisation, matching, geometric verification, track
building, and the final reconstruction.

| Module | Contents |
|---|---|
| `mv3d.datasets.rendered` | exact renderer for textured planar faces: one homography per face, an exact per-pixel z-buffer by back-projection, 2× supersampling, Lambertian shading, Gaussian sensor noise; ground-truth transfer of a pixel between views with an occlusion test; point-to-surface distance |
| `mv3d.features.detection` | SIFT / ORB (OpenCV); SIFT positions corrected by −0.25 px (section 1.2) |
| `mv3d.matching.pairwise` | ratio test + mutual check; verification with our 8-point RANSAC or OpenCV 5-point USAC_MAGSAC; union-find tracks that drop components with two keypoints in one image |
| `mv3d.sfm.pipeline` | images → features → exhaustive pair matching → verification → tracks → Phase 2 incremental SfM |
| `mv3d.evaluation.correspondence` | ground-truth correctness of matches and tracks |
| changes to Phase 2 code | BA normal equations assembled block-sparse (5.6× faster); a COLMAP-like "geometric" BA schedule; optional OpenCV P3P registration. Phase 2 defaults and results are unchanged. |

**Tests:** 11 new tests (renderer 5, features/matching 3, image pipeline 2, CLI 1). Full suite: **173 passed** in 192 s.

**Main results.** The scene is 32 rendered views (two rings of 16), 640×480, σ = 2 DN sensor noise.
- SIFT registers **32/32 cameras in all 3 scenes**, with a median rotation error of **0.054°**,
  a median centre error of **3.1 mm**, and a median point-to-surface distance of **1.6 mm**.
- Without 2-view points (min views 3), the 90th percentile falls from 10.8 mm to 4.9 mm and
  points off by more than 5 cm fall from 65 to 0.
- ORB makes 1.8× more points but is less accurate: its median rotation and centre errors are 2.1–2.2× larger, and its median surface distance is 3.4× larger.
- The −0.25 px SIFT correction removes a measurable bias, but it barely changes the
  reconstruction: BA absorbs a constant image shift as a 0.018° camera rotation.

## 1. Validation of the test bed

### 1.1 Renderer

| Check | Result |
|---|---|
| raster depth vs exact ray-face intersection, all pixels | max difference 0.0; face id agrees on 100 % of pixels |
| back-projected hit points lie on their face | to 1e-15 m |
| transfer A→B→A of a pixel | 1.2e-12 px round trip |
| centroid of a rendered Gaussian blob vs its projected centre (supersample 1, 2, 3) | ≤ 0.0035 px |

The supersampled render uses `f_h = k f`, `c_h = k(c + 0.5) − 0.5` and is then reduced with
INTER_AREA. The last row confirms that the renderer adds no sub-pixel shift. Without this check,
the next finding could not be told apart from a renderer bug.

Limiting the raster to each face's projected bounding box cut rendering from 19 s to 3.2 s for
16 views, with a bit-identical image.

### 1.2 SIFT positions in OpenCV 5.1.0 are offset by +0.25 px

On analytic blobs, OpenCV's SIFT keypoints sit **+0.25 px** from the true centre in both u and v
(std 0.009–0.02 px). The offset is the same in octaves −1, 0 and 1. With blob σ = 8 it is
0.232 px. ORB shows no consistent sub-pixel offset. `detect(..., correct_offset=True)`, the
default, subtracts 0.25 px.

The matched-pair residuals in section 2.2 confirm this independently. Note that a pair residual
compares two keypoints that carry the same offset, so most of a common shift cancels there. It
is not a measurement of the absolute offset.

## 2. Matching and verification vs viewpoint change

There are 3 scenes, and 16 pairs per group and scene. Same-ring pairs are 1–4 steps of 22.5°
apart; cross-ring pairs are about 11° apart in azimuth on different rings. A match is
**correct** if the second keypoint lies within 2 px of the exact transfer of the first and the
point is not occluded. The table gives medians for SIFT (offset corrected) at ratio 0.8.
Verification uses MAGSAC with a 2 px threshold, at least 15 inliers, and 1000 iterations.

| Viewpoint change | 22.5° | 45° | 67.5° | 90° | other ring |
|---|---|---|---|---|---|
| putative matches / pair | 187 | 82 | 60 | 55 | 104 |
| putative precision | 0.75 | 0.44 | 0.20 | 0.13 | 0.62 |
| recall of correct putatives after verification | 0.98 | 0.88 | 0.65 | 0.42 | 0.97 |
| verified matches / pair | 150 | 35 | 9.2 | 3.7 | 68 |
| **verified precision** | **0.92** | **0.87** | **0.87** | **0.85** | **0.95** |
| correct verified matches / pair | 139 | 30 | 8.0 | 2.8 | 64 |
| pairs accepted (≥ 15 inliers) | 1.00 | 0.81 | 0.25 | 0.13 | 0.94 |
| verification time / pair [ms] | 4.8 | 16.5 | 22.9 | 24.7 | 6.8 |

**Effect of the ratio test.** Moving from 0.7 to 0.9 at 22.5° trades verified precision
(0.94 → 0.90) for matches (108 → 165 correct per pair). At 90°, a ratio of 0.9 halves the
verified precision (0.69), so the default of 0.8 is a reasonable compromise.

**ORB** (2650 keypoints per image vs 960 for SIFT) has slightly higher putative precision at
small angles and more correct verified matches. Its verified precision is lower at every angle:
0.85 vs 0.92 at 22.5°, and 0.78 vs 0.85 at 90°.

**About 8 % of the matches that pass verification are still wrong by more than 2 px**, even at
22.5°. A 2 px Sampson threshold can only reject errors across the epipolar line; a wrong match
that slides along it passes. This was not investigated further in Phase 3 (section 6).

### 2.2 Localisation of correct matches

These are correct verified matches at 22.5°: the second keypoint minus the exact transfer of the
first.

| Detector | mean u [px] | mean v [px] | RMS u / v [px] |
|---|---|---|---|
| SIFT, raw OpenCV positions | +0.076 | −0.033 | 0.55 / 0.46 |
| SIFT, offset corrected | +0.016 | +0.001 | 0.55 / 0.46 |
| ORB | −0.033 | +0.042 | 0.74 / 0.68 |

The correction removes the residual bias. The noise (RMS ≈ 0.5 px per coordinate) is the same
with or without it and is far larger than the bias. ORB localises about 1.4× worse than SIFT.

Figures: `docs/figures/phase3/matching.png`, `docs/figures/phase3/localisation.png`.

## 3. End-to-end reconstruction

The scene has 32 views and three textured boxes on a textured ground plane. The pipeline
configuration is `phase3.pipeline`: SIFT with contrast threshold 0.02, ratio 0.8 + mutual
check, MAGSAC, tracks, and incremental SfM with OpenCV P3P registration, a geometric BA
schedule (growth 1.25), a Cauchy loss with 1 px scale, and a 2 px filter. Each reconstruction is
aligned to the ground truth by a Sim(3) fit on the camera centres. The table gives medians over
3 scenes, with [min, max] where useful.

| Variant | registered | points | rotation err median / max [°] | centre err median / max [mm] | surface dist. median / p90 / p99 [mm] | within 5 mm | points > 5 cm | reproj. RMS [px] | total time [s] |
|---|---|---|---|---|---|---|---|---|---|
| **SIFT** | 32/32 ×3 | 3602 | 0.054 / 0.20 | 3.1 / 13 | **1.6** / 10.8 / 100 | 0.78 | 65 | 0.32 | 56 |
| SIFT, raw positions | 32/32 ×3 | 3573 | 0.058 / 0.19 | 3.3 / 13 | 1.6 / 10.6 / 101 | 0.78 | 64 | 0.32 | 56 |
| SIFT, min views 3 | 32/32 ×3 | 1572 | 0.054 / 0.15 | 3.2 / 10 | **1.1 / 4.9 / 17** | **0.91** | **0 [0, 1]** | 0.35 | 55 |
| SIFT, noise σ = 8 DN | 31/32, 31/32, 32/32 | 2879 | 0.097 / 0.34 | 6.2 / 19 | 3.8 / 18.2 / 179 | 0.59 | 72 | 0.38 | 51 |
| ORB | 32/32 ×3 | 6664 | 0.116 / 0.29 | 6.8 / 17 | 5.5 / 18.7 / 57 | 0.45 | 86 | 0.39 | 64 |

**Tracks.** 79 % of SIFT tracks are fully consistent with the ground truth: every observation is
within 2 px of the transfer from every other. Among the tracks that end up in the
reconstruction, the figure is 83 %. For ORB the figures are 72 % and 75 %. Track building drops
70 SIFT components (430 for ORB) because they contain two keypoints in one image.

**The gross points are 2-view points.** Points more than 5 cm off the surface (65, or 1.8 %) are
eliminated by requiring 3 views: 0 in two scenes and 1 in the third. That requirement keeps
44 % of the points.

**Offset correction.** The end-to-end differences (rotation 0.054° vs 0.058°, centre 3.1 vs
3.3 mm) are within the spread across scenes. This is expected: with f = 800 px, a constant
0.25 px shift in every image is equivalent to a 0.25/800 rad = 0.018° rotation of every camera,
which BA absorbs. The correction matters for absolute measurements: a 0.018° pointing bias, or
a 0.25 px bias in any per-image measurement.

**Time** for SIFT on 32 views (median) is 56 s:
- features 1.8 s;
- matching 4.5 s;
- verification 10.3 s for 496 pairs;
- tracks 0.07 s;
- SfM 39 s.

Figures: `docs/figures/phase3/end_to_end.png` and `docs/figures/phase3/reconstruction_example.png`
(scene 0: input image, points coloured by error, top view with cameras, error histogram).

## 4. Self-calibration from image tracks

Starting from each SIFT reconstruction, the shared intrinsics were perturbed by fx +2 % (16 px),
fy −1 % (8 px), cx +3 px and cy −2 px. BA then refined them, with a Cauchy loss, 1 fixed camera
and 1 scale camera. The table gives the absolute errors after BA.

| Scene | fx [px] | fy [px] | cx [px] | cy [px] |
|---|---|---|---|---|
| 0 | 0.010 | 0.24 | 0.41 | 0.44 |
| 1 | 2.08 | 0.54 | 0.29 | **2.40** |
| 2 | 0.10 | 0.12 | 0.55 | 0.98 |

The focal lengths are recovered well in 2 of 3 scenes. The principal point is weakly determined:
in scene 1, cy ends up **slightly worse than its 2 px starting error**. The two-ring layout has
no null direction (the Phase 2 rank analysis), but it is evidently poorly conditioned in cy,
where both rings look slightly down at the scene. Self-calibration from these image tracks is
**not reliable** for the principal point.

## 5. Speed-ups made in Phase 3

| Change | Before | After |
|---|---|---|
| BA normal equations: dense `(M, 2, D)` Jacobian → block-sparse assembly with `np.bincount` | 341 s (32 views, BA after every registration) | ≈ 60 s; same results (BA/SfM tests, SciPy agreement unchanged) |
| BA schedule "geometric" (BA when the registered count has grown by 1.25×) | ≈ 60 s of BA | ≈ 22 s |
| registration: our Python P3P-RANSAC → OpenCV P3P + our refinement (`solver: cv2_p3p`) | 50–78 s (iteration cap reached on failed candidates) | 0.2 s |
| verification: our 8-point (188 s / 120 pairs) → MAGSAC 10 000 iterations → MAGSAC 1 000 iterations | 81 s / 496 pairs | 11.7 s / 496 pairs, same accepted pairs (186 vs 188) and precision (0.907) |
| rendering restricted to the face bounding box | 19 s / 16 views | 3.2 s, bit-identical |

## 6. Problems met, limitations, open points

**Problems met (all fixed):**
- **Face normals pointed inward** (assertion). Fixed by building faces from an outward normal
  and `v = n × u`.
- **Spacing too wide.** With 8 cameras per ring (45°), only 2 cameras registered. Moving to 16
  per ring (22.5°) gives 32/32.
- **SIFT contrast threshold** 0.04 gave about 650 keypoints per image; 0.02 gives about 1000.

**Limitations and open points:**
- **A single ring stalls at the registration gate.** Found while writing the unit test: 16 views
  on one ring, 22.5° apart. Adjacent pairs have 65–168 verified inliers, but 72 % of tracks have
  length 2. A new camera therefore sees only about 22 points that are already triangulated, and
  PnP finds 16 inliers against a gate of 20. Registration stops at 5/16. With a gate of 12 it
  reaches 9/16; with a gate of 8 it reaches 16/16 (max rotation error 0.13°). The two-ring layout
  avoids this because cross-ring pairs lengthen the tracks. A lower gate risks wrong
  registrations; this has not been measured. The tests use two rings.
- **About 8 % of verified matches are wrong** by more than 2 px (section 2). Likely causes,
  pending investigation: errors sliding along the epipolar line, occlusion edges / T-junctions,
  and repeated texture.
- **Synthetic texture.** Procedural noise and shapes on planes; no specularities, no blur, no
  lens distortion, no rolling shutter. The absolute numbers are therefore optimistic; the
  relative comparisons are the result.
- **Exhaustive matching** costs O(V²): 496 pairs for 32 views.
- **Principal-point self-calibration is unreliable** on this layout (section 4).
- 3 scenes per setting. The spread is given as [min, max], not as a confidence interval.

## 7. Reproduction and tests

```bash
python experiments/phase3_images.py            # 20 min; --quick for a 1-scene smoke test
python experiments/phase3_images.py --figures-only   # redraw from outputs/experiments/phase3
python -m pytest -q
```

New tests:
- `tests/unit/test_rendering.py`: outward normals and determinism, depth vs exact ray queries, transfer round trip, blob centroid (2 supersampling factors).
- `tests/unit/test_features_matching.py`: SIFT offset measured and corrected, matching of identical images, union-find tracks.
- `tests/unit/test_image_pipeline.py`: 24 rendered views, all registered, rotation < 0.5°,
  median surface distance < 5 mm.
- `tests/integration/test_phase3_cli.py`: reduced configuration end to end.

Full suite: **173 passed** (162 from Phases 0–2 plus 11 new) in 192 s.

## 8. Recommendations for Phase 4

1. **Dense reconstruction** (two-view stereo → multi-view stereo, the next roadmap items) on the
   same rendered scenes. The renderer provides exact depth maps, so depth error can be measured
   per pixel.
2. **Registration robustness** with short tracks: an adaptive inlier gate, or registration from
   2D–2D relative poses to registered neighbours. Measure false registrations explicitly.
3. **Match quality:** classify the remaining 8 % of wrong verified matches by cause before
   changing the verification.
4. **Real images:** a small captured sequence with a calibrated camera, as a check that the
   synthetic conclusions carry over. This needs the user to capture images.
