# Learning-based multi-view stereo, and its relation to classical MVS

**Original methods:**
* Y. Yao, Z. Luo, S. Li, T. Fang, L. Quan, *MVSNet: Depth Inference for Unstructured Multi-view
  Stereo*, ECCV 2018, [arXiv:1804.02505](https://arxiv.org/abs/1804.02505);
* point-map regression: S. Wang et al., *DUSt3R*, CVPR 2024,
  [arXiv:2312.14132](https://arxiv.org/abs/2312.14132);
* V. Leroy et al., *MASt3R*, ECCV 2024, [arXiv:2406.09756](https://arxiv.org/abs/2406.09756).

**In this repository:** none of these networks is integrated in Phase 6. This document
gives the theory and the feasibility assessment (section 5). The dense reconstruction of
Phase 6 is *assembled from learned two-view depth maps* (RAFT-Stereo on rectified pairs) and
fused with the Phase 4 engine. It is not an end-to-end learned MVS model.

## 1. Plane sweep with differentiable homographies

Take a reference camera `0` and sources `i`, with relative pose `(R_i, t_i)` (reference to
source). A fronto-parallel plane `n^T X = z` (`n = (0, 0, 1)` in the reference frame) induces
the homography

`H_i(z) = K_i (R_i - t_i n^T / z) K_0^-1`

(Phase 4 uses the same formula with the opposite sign convention for the plane offset).
Warping source *features* `F_i` with `H_i(z_k)` for `k = 1..D` depth hypotheses, using
bilinear sampling (differentiable in `F_i` and in the pose), gives a feature volume
`V_i (C, D, H, W)` aligned with the reference.

## 2. Cost volume

MVSNet uses a *variance* across views:

`C(c, k, p) = (1/N) sum_i (V_i(c, k, p) - mean_i V_i(c, k, p))^2`, of size `(C, D, H/4, W/4)`.

This handles any number of views symmetrically. Phase 4 and 5 instead use a *scalar*
photometric score per hypothesis (ZNCC, mean or best-k over views). A learned cost keeps a
`C`-dimensional feature distance and lets the regularisation decide how to combine it.

## 3. Regularisation and depth regression

A 3D U-Net (`3x3x3` convolutions over `(D, H, W)`) maps `C` to a single channel. A softmax over
depth then gives a probability volume `P(k, p)`, and the depth is its expectation:

`z(p) = sum_k z_k P(k, p)` (soft-argmin, sub-hypothesis precision, differentiable).

The supervision is an L1 loss on valid ground-truth pixels. Confidence is the probability mass
near the estimate, and is used to filter before fusion. Memory is `O(C D H W)`, which is why
MVSNet works at 1/4 resolution and why later work uses cascades (coarse-to-fine `D`) or
recurrent regularisation (R-MVSNet).

## 4. Correspondence between classical and learned MVS

| Step | Classical (this repository) | Learned (MVSNet family) |
|---|---|---|
| Features | grey levels in a window | CNN features `(C, H/4, W/4)` |
| Hypotheses | plane families / per-pixel planes (PatchMatch) | fronto planes `z_1..z_D` (inverse depth) |
| Warping | homography `H_i(z)`, bilinear | the same homography, differentiable |
| Matching cost | ZNCC, best-k of sources | variance of features (learned metric) |
| Aggregation | SGM paths, PatchMatch propagation | 3D CNN regularisation |
| Depth | winner-take-all + parabola, or plane | soft-argmin expectation |
| Validity | ZNCC threshold, LR check | probability / confidence threshold |
| Fusion | geometric consistency across views (Phase 4) | the same kind of consistency check |

RAFT-Stereo (two views) is the recurrent counterpart: its correlation volume is the
cost volume, and its GRU updates replace both regularisation and regression.

## 5. Feasibility of one additional model (section 14 of the Phase 6 brief)

This assessment is based on the published papers and repositories. **Nothing in this
section was installed or measured; licence statements are as the authors publish them and
were not re-verified for this phase. They are pending.**

* **MVSNet / CasMVSNet:**
  * *For:* scientific relevance (direct learned counterpart of Phase 4/5), and metric depth
    with known poses, so our evaluation applies unchanged.
  * *Against:* DTU-trained checkpoints assume DTU-like depth ranges and intrinsics. They would
    need our poses and depth ranges (we have both from SfM).
* **DUSt3R / MASt3R:**
  * *For:* pose-free point maps, which is a different question.
  * *Against:* the output is up to an unknown similarity, so it needs a documented Sim(3)
    alignment. The models are large (ViT-Large, about 2 GB checkpoints) relative to our
    8 GB GPU and 15 GB of free disk. The weights' licence is, to our knowledge,
    non-commercial (pending).

Recommendation for Phase 7: a cascade MVSNet variant with our SfM poses, because it is
directly comparable with Phase 5 PatchMatch on the same metrics. DUSt3R/MASt3R only if
pose-free reconstruction becomes a research question.
