# Learned local features: SuperPoint

**Original method:** D. DeTone, T. Malisiewicz, A. Rabinovich, *SuperPoint: Self-Supervised
Interest Point Detection and Description*, CVPR Workshops 2018,
[arXiv:1712.07629](https://arxiv.org/abs/1712.07629).

**In this repository:** we use the authors' released network and weights through the
inference file distributed with LightGlue (`third_party/LightGlue/lightglue/superpoint.py`,
commit `5a650c4`), wrapped by `mv3d.neural.features.lightglue.Extractor`. We do not train
SuperPoint. The weights and that file are licensed by Magic Leap for *academic or
non-profit non-commercial research use only*. They are downloaded at run time and never
committed.

## 1. Architecture (tensor sizes for a grey image `H x W`, `H, W` divisible by 8)

```
image (1, H, W)
  | shared VGG-style encoder: conv3x3 64, 64 | maxpool | 64, 64 | maxpool | 128, 128 | maxpool | 128, 128
  v
B = (128, H/8, W/8)  -- shared by both heads
  |-------------------------------|
  | detector head                 | descriptor head
  | conv3x3 256, conv1x1 65       | conv3x3 256, conv1x1 256
  v                               v
logits (65, H/8, W/8)             D_coarse (256, H/8, W/8)
softmax over 65 channels          L2-normalised per cell
drop channel 65 ("dustbin")       bilinearly interpolated at keypoints,
depth-to-space 8x8                L2-normalised again
heatmap (H, W) in [0, 1]          descriptors (N, 256)
```

* **Keypoint probability map.** Each `8 x 8` cell has 64 pixel classes plus a *dustbin*
  class, "no keypoint in this cell". A softmax over the 65 logits, with the dustbin dropped
  and the 64 values rearranged into the cell, gives a full-resolution heatmap.
  Non-maximum suppression (radius 4 px), a threshold (0.0005 in the configuration used
  here), border removal (4 px) and a top-k limit then produce the keypoints. Their positions
  are integer heatmap indices, i.e. zero-based pixel centres, which is this repository's
  convention.
* **Descriptor map.** The descriptor head produces a coarse, 1/8-resolution map that is
  sampled at sub-cell positions. Normalising to unit L2 norm makes the inner product a
  cosine similarity: `||d_a - d_b||^2 = 2 - 2 d_a^T d_b`.

## 2. Training (original work; not reproduced here)

1. **MagicPoint.** The detector head is first trained with full supervision on rendered
   synthetic shapes (corners of lines, polygons, cubes).
2. **Homographic adaptation.** Pseudo ground truth for real images is made by warping each
   image with `N_h` random homographies `H_k`, running the detector, warping the heatmaps
   back and averaging:

   `F(I) = (1/N_h) sum_k H_k^-1 f(H_k(I))`.

   A point is then repeatable under viewpoint change by construction. This is the
   self-supervision of the title.
3. **Joint training** on pairs `(I, H(I))` with known homography. The loss is the
   detector cross-entropy on both images plus a descriptor hinge loss over all cell pairs
   `(c, c')`:

   `l_d = s max(0, m_p - d^T d') + (1 - s) max(0, d^T d' - m_n)`,

   with `s = 1` when the warped cell centre of `c` lies within 8 px of `c'`. The paper
   uses `m_p = 1`, `m_n = 0.2` and weights the positive term by `lambda_d = 250` to
   balance the many negatives.

## 3. Relation to SIFT (Phase 3)

| | SIFT (Lowe 2004) | SuperPoint |
|---|---|---|
| Detector | DoG extrema in scale space, sub-pixel quadratic fit | learned heatmap, integer pixels after NMS |
| Scale / orientation | estimated per keypoint (invariance by normalisation) | none (invariance only as far as learned) |
| Descriptor | 128-D gradient histograms | 256-D learned, unit norm |
| Sub-pixel accuracy | yes (by fitting) | no (pixel grid of the heatmap) |

The missing sub-pixel refinement is relevant for this repository's metrics. Its effect is
measured, not assumed, in `docs/phase6_report.md` (matching residuals and SfM accuracy).
