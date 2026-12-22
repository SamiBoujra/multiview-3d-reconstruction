# Learned feature matching: LightGlue

**Original method:** P. Lindenberger, P.-E. Sarlin, M. Pollefeys, *LightGlue: Local Feature
Matching at Light Speed*, ICCV 2023, [arXiv:2306.13643](https://arxiv.org/abs/2306.13643).
LightGlue builds on SuperGlue (P.-E. Sarlin et al., CVPR 2020,
[arXiv:1911.11763](https://arxiv.org/abs/1911.11763)).

**In this repository:** the authors' code and weights (Apache-2.0; `third_party/LightGlue`,
commit `5a650c4`), installed as the `lightglue` package. `mv3d.neural.features.lightglue.Matcher`
wraps it and uses the authors' defaults: 9 layers, 4 heads, `depth_confidence = 0.95`,
`width_confidence = 0.99`, `filter_threshold = 0.1`. The matches go into **our** geometric
verification (MAGSAC essential matrix), tracks and incremental SfM (Phases 1-3) through the
hooks of `mv3d.sfm.pipeline.run_image_sfm`. We do not train LightGlue.

## 1. Inputs and tensor sizes

Image A has `M` keypoints and image B has `N`. Inputs are positions `p in R^{M x 2}`
(normalised by the image size to about `[-1, 1]`) and descriptors `d in R^{M x D_in}`
(`D_in = 256` for SuperPoint, 128 for SIFT). The descriptors are projected to the state
dimension `D = 256`: `x^0 = W_in d`. For SIFT, scale and orientation are appended to the
position (`add_scale_ori`), and RootSIFT descriptors are used.

## 2. One layer = self-attention + cross-attention

For every point `i` of image `I in {A, B}`, with the other image `S` and
`x_i <- x_i + MLP([x_i | m_i])`:

* **self-attention** (`S = I`): `a_ij = q_i^T R(p_j - p_i) k_j`. Here `R(.)` is a
  *rotary* encoding of the relative position: a block-diagonal rotation whose angles are
  learned Fourier features `cos/sin(W_r p)` of the positions. Attention therefore depends
  on *relative* geometry only, and is computed by rotating `q` and `k`;
* **cross-attention** (`S` = the other image): `a_ij = k_i^T k_j` (bidirectional, one
  similarity matrix for both directions), with no positional term;
* `m_i = sum_j softmax_j(a_ij / sqrt(D_h)) v_j`, with 4 heads of `D_h = 64`.

Per layer: `O((M + N)^2 D)` for self-attention and `O(M N D)` for cross-attention.

## 3. Correspondence confidence and rejection

After the last layer, a linear map gives a similarity `S_ij = <W x^A_i, W x^B_j>`
(`M x N`). Each point also has a *matchability* `sigma_i = sigmoid(w^T x_i + b)`. The soft
assignment is

`P_ij = sigma^A_i sigma^B_j softmax_k(S_kj)_i softmax_k(S_ik)_j`

(dual softmax, computed in the log domain). A pair is accepted if `P_ij` is the maximum of
its row and of its column (mutual) and `P_ij > filter_threshold`. Low matchability lets the
network *reject* points that have no correspondence, for example occluded or outside the
other image. Training (original work): negative log-likelihood of `P` on ground-truth
matches plus `log(1 - sigma)` for unmatchable points, at every layer.

## 4. Adaptive depth and width

* **Depth (early exit).** After layer `l`, a small head predicts each point's confidence
  that its assignment is final. Inference stops when the fraction of confident points
  exceeds `depth_confidence` (0.95). The confidence threshold per layer is
  `0.8 + 0.1 exp(-4 l / L)`. Easy pairs (small viewpoint change) use fewer layers.
* **Width (pruning).** A point with matchability below `1 - width_confidence` (0.01) is
  removed from later layers, but only once it is confident. This makes later layers cheaper.

## 5. Relation to the classical matcher (Phase 3)

The Phase 3 matcher compares descriptors independently: nearest neighbour, Lowe ratio
0.8, mutual check. LightGlue's decision for one point depends on all the others, both
their descriptors and their *positions*, so it can enforce spatial consistency before any
geometric model is fitted. The geometric verification afterwards is unchanged (ours), and
it is the same for all methods in the comparison.
