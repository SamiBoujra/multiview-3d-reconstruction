# Deep stereo matching: RAFT-Stereo, training, and our small network

**Original methods:**
* L. Lipson, Z. Teed, J. Deng, *RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo
  Matching*, 3DV 2021, [arXiv:2109.07547](https://arxiv.org/abs/2109.07547);
* Z. Teed, J. Deng, *RAFT*, ECCV 2020, [arXiv:2003.12039](https://arxiv.org/abs/2003.12039);
* soft-argmin regression: A. Kendall et al., *GC-Net*, ICCV 2017,
  [arXiv:1703.04309](https://arxiv.org/abs/1703.04309);
* Scene Flow synthetic training data: N. Mayer et al., CVPR 2016,
  [arXiv:1512.02134](https://arxiv.org/abs/1512.02134);
* mixed precision: P. Micikevicius et al., ICLR 2018,
  [arXiv:1710.03740](https://arxiv.org/abs/1710.03740).

**In this repository:**
* RAFT-Stereo is the authors' code (MIT, `third_party/RAFT-Stereo`, commit `6e93ed2`), imported
  unchanged. `mv3d.neural.stereo.raft_stereo` is our adapter: it builds the model, loads
  checkpoints, maps the sign and patches mixed precision.
* The training loop (`mv3d.neural.training`) is ours. It follows the authors'
  `train_stereo.py` where stated.
* `mv3d.neural.stereo.tiny.TinyStereo` is our own small network.

## 1. Stereo geometry

For a rectified pair (same rotation, intrinsics, and rows), a point at depth `Z` projects to
`u_L` and `u_R = u_L - f B / Z`, so

`d = u_L - u_R = f B / Z` (`+ doffs` if the principal points differ, `doffs = c_x,L - c_x,R`).

Differentiating gives `|dZ| = Z^2 |dd| / (f B)`: a constant disparity error becomes a depth
error that grows with `Z^2` (Phase 4). The networks here receive and output disparities. The
conversion to depth is `Z = f B / (d - doffs)`, and is undefined (NaN) for `d <= doffs`.

**Sign convention.** RAFT-Stereo predicts the horizontal *flow* of the left image,
`u_R - u_L = -d`. Its dataset code builds targets as `flow = -disp`. Our adapter returns
`d = -flow`. The analytic test (a right image shifted by 6 px) checks this.

## 2. RAFT-Stereo (default configuration, as used)

Sizes for a padded input `(B, 3, H, W)` with `H, W` divisible by 32 and `n_downsample = 2`
(features at 1/4 resolution):

1. **Feature encoder** `f_theta` (fnet): a residual CNN with instance norm, applied to both
   images with shared weights, giving `F_L, F_R` of size `(B, 256, H/4, W/4)`.
2. **Context encoder** (cnet): a residual CNN with batch norm, applied to the left image only.
   It produces, at 1/4, 1/8 and 1/16 resolution, the initial GRU hidden states
   (`tanh`, 128 channels each) and context features (`relu`). The context features are mapped
   once by conv to the GRU gate biases `c_z, c_r, c_q`.
3. **Correlation volume** (1D, same row only):

   `C(i, j, k) = sum_h F_L(h, i, j) F_R(h, i, k) / sqrt(256)`, size `(B, H/4, W/4, W/4)`.

   A pyramid of 4 levels is built by average pooling along `k` by 2, 4 and 8. The full
   volume is computed once and is not regularised.
4. **Iterative update.** The disparity estimate `d^t` (1/4 resolution, starting at 0) is used
   to look up the pyramid at `k = j - d^t / 2^l + r`, `r in {-4, ..., 4}`, with linear
   interpolation. This gives 4 x 9 = 36 correlation features per pixel. A motion encoder
   combines them with `d^t`. Three convolutional GRUs (1/16, 1/8, 1/4, connected through
   pooling and upsampling) update their hidden states:

   ```
   z = sigmoid(conv([h, x]) + c_z)     r = sigmoid(conv([h, x]) + c_r)
   q = tanh(conv([r * h, x]) + c_q)    h <- (1 - z) * h + z * q
   ```

   A head on the 1/4-resolution state outputs `Delta d`, and `d^{t+1} = d^t + Delta d`. The
   vertical component is set to zero ("project flow onto epipolar").
5. **Convex upsampling.** Each full-resolution value is a convex combination (softmax over
   9 weights) of its 3x3 coarse neighbours, multiplied by 4. The weights are predicted per
   pixel from the hidden state, giving `(B, 1, H, W)`.

There are 11 116 176 parameters (measured). The authors use 22 iterations in training and
32 in evaluation (`valid_iters`).

**Multi-scale representation.** The correlation pyramid gives a large receptive field in
disparity: level 3 covers `+-4 x 8 x 4 = +-128` full-resolution pixels around the estimate.
The multilevel GRUs propagate information across the image, which lets the network fill
textureless regions from their context.

## 3. Supervised loss and validity masks

With predictions `d_1 .. d_T` and ground truth `d*` on the mask `Omega`:

`L = sum_t gamma^(15 (T - t) / (T - 1)) * (1/|Omega|) sum_{p in Omega} |d_t(p) - d*(p)|`

This is the authors' `sequence_loss` with `loss_gamma = 0.9`. The exponent is rescaled so the
first prediction always gets weight `0.9^15` whatever `T` is. `Omega` contains pixels that are
valid and have `|d*| < 700`.

In our dataset, `Omega` is the *non-occluded* mask: surface pixels whose 3D point is visible
in the right image. This is decided by exact ray casting (`mv3d.datasets.rendered.transfer`).
Occluded pixels have a true disparity (that of their surface), but no photometric evidence.
They are excluded from supervision and evaluated separately ("occluded" region).

**Occlusion handling.** RAFT-Stereo has no explicit occlusion model. Occluded pixels get a
disparity extrapolated by the GRU from context. Classical methods mark them invalid with a
left-right check (Phase 4).

## 4. Fine-tuning procedure (ours, following the authors' Middlebury fine-tuning)

AdamW (`eps = 1e-8`, weight decay `1e-5`), learning rate `2e-5` with one-cycle schedule
(1 % warm-up, linear decay), 4000 steps, batch 2, 22 iterations, gradient-norm clipping at
1.0, batch-norm statistics frozen, and mixed precision. The authors' crop (384 x 1000) is
larger than our 480 x 640 images, so we use 320 x 512 crops. The spatial scale `2^U(-0.2, 0.4)`
is the authors'. Photometric jitter is applied per image (gain, offset, gamma, noise). A
vertical flip is applied to both images, which leaves disparity unchanged. There is no
horizontal flip: it would swap the cameras and need the right disparity map.

Mixed precision computes convolutions and GRUs in fp16 under `autocast`. RAFT-Stereo keeps the
correlation volume in fp32 for the "reg" implementation. Gradients are scaled (`GradScaler`)
to avoid fp16 underflow, and unscaled before clipping.

## 5. Our small stereo network (trained from scratch)

`mv3d.neural.stereo.tiny.TinyStereo` (495 424 parameters, measured):

```
I_L, I_R (B,3,H,W) --shared encoder f_theta (2 stride-2 convs, 2 residual blocks)--> F_L, F_R (B,48,H/4,W/4)
correlation  S(p, k) = <F_L(p), F_R(p - k e_x)> / sqrt(48),  k = 0..47  -> (B, 48, H/4, W/4)
regularisation (2D U-Net over [S | F_L], residual)            -> S'
soft-argmax  d_q(p) = sum_k k softmax_k S'(p, k)               -> (B, 1, H/4, W/4)
d = 4 * bilinear_upsample_x4(d_q)                              -> (B, 1, H, W)
```

The sign is consistent: `S` is a *similarity* (large means a good match), so the
expectation uses `softmax(+S)`. This equals GC-Net's soft-argmin over the *cost* `-S`. The
maximum disparity is 192 px.

The quarter-resolution features are centred at full-resolution pixel `4j` (stride-2
convolutions with "same" padding), while bilinear upsampling with `align_corners=False`
assumes centres at `4j + 1.5`. This shifts the *position* of the predicted map by 1.5 px. It
does not change disparity values, and the following layers can partly learn to compensate.
This is accepted for an educational model and listed among its limitations.

Differences from RAFT-Stereo:
* a bounded, regularised cost volume instead of unbounded iterative lookup;
* one prediction instead of a sequence;
* 22 times fewer parameters.

## 6. What the classical methods do instead (Phase 4/5)

SGM aggregates a hand-designed matching cost (Census, ZNCC) along 8 paths with smoothness
penalties `P1`, `P2`. PatchMatch (Phase 5) searches slanted planes per pixel with a
window-based ZNCC. Both decide validity explicitly (left-right check, ZNCC threshold) and
produce holes. RAFT-Stereo learns both the matching cost (features) and the regularisation
(GRUs), and returns a disparity everywhere. This is why coverage and accuracy must be reported
together.
