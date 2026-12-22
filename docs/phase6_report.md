# Phase 6 report: learned features, learned stereo, and reconstruction from learned depth

*Date: 2026-12-22. Branch `phase-6`, built on Phase 5 (`da157cd`). Every number in this report
was produced by the Phase 6 scripts listed in section 17, from the outputs in
`outputs/experiments/phase6/` and `outputs/training/`. Nothing was estimated or completed by
hand. GPU work ran on one RTX 5070 Laptop GPU (8 GB) and CPU work on an i7-13650HX (section 6).
Where the GPU and CPU are compared, both are named.*

## 0. Summary

| Question | Answer (measured) |
|---|---|
| Do learned matchers beat SIFT + ratio test? | They find 3–14× more correct verified matches per pair and keep pairs registrable up to 90° viewpoint change (SIFT + LightGlue: 66 % of 90° pairs verified, vs 12 %). **But SfM accuracy does not improve.** Median rotation error is 0.066° for SIFT + LightGlue vs 0.054° for SIFT + ratio. SuperPoint + LightGlue is worse (0.117°) and registered only 38 % of the cameras of one scene. |
| Do learned stereo networks beat classical stereo? | Yes, by a wide margin, on every split and every surface class. On the synthetic test split, bad-3 counting missing pixels as errors is 0.8–1.1 % for RAFT-Stereo vs 23.5–38.7 % for SGM / SGBM / PatchMatch. On Middlebury (15 real pairs, quarter resolution) it is 4.9–6.0 % vs 16.9–23.7 %. |
| Does fine-tuning on our synthetic data help? | **Mixed.** The *median* per-pair error drops on all three test splits: by 46 % on test (0.124 → 0.067 px), 38 % on test_geometry (0.117 → 0.072 px) and only 10 % on test_texture (0.078 → 0.070 px) *(corrected in Phase 6.5: this sentence previously said it "halves on all three"; see Errata)*. But fine-tuning **creates large failures on images dominated by repeated textures**: one test pair goes from 4.1 to 17.8 px EPE, and one unseen-geometry pair reaches 20–41 px. The *mean* EPE on the test split is therefore not better (0.235 pretrained, 0.264 fully fine-tuned). On real Middlebury images, full fine-tuning is worse (EPE 0.907 → 1.053 px). The frozen-encoder variant is about neutral (0.871 px). |
| Is our small network trained from scratch useful? | It trains (495 k parameters, 10 min) to 1.00 px validation EPE, with full coverage. Counting missing pixels, it beats every classical method on the synthetic tests (bad-3 incl. missing 5.8 % on the test split; *corrected in Phase 6.5 from 2.8 %, see Errata*), but on Middlebury its EPE is 4.4 px. |
| Robustness | Learned models degrade gracefully under blur, defocus and exposure change. The pretrained RAFT-Stereo **collapses at sensor noise σ = 20 DN** (EPE 61 px); the fine-tuned one does not (0.50 px). **Fine-tuning reduced robustness to vertical misalignment** (3 px shift: 1.56 px vs 0.92 px EPE). A 0.5° yaw calibration error affects every method equally (≈ 6.5 px ≈ f·θ): it is a geometric bias that no matcher can detect. |
| Dense reconstruction from learned two-view depth | With true poses, fine-tuned RAFT-Stereo depth fused over 32 views gives F@5 0.922 / 0.926 (two scenes), vs 0.581 / 0.584 for SGM census through the same pipeline and 0.902 / 0.881 for Phase 5 multi-view PatchMatch. **At 2 mm, PatchMatch remains clearly better** (F@2 0.72 vs 0.55). With SfM poses, F@5 is 0.876 / 0.917 (fine-tuned RAFT) vs 0.889 / 0.873 (PatchMatch). |
| Training | Three runs, all **completed** (4000 steps each): RAFT-Stereo fine-tuned with the feature encoder frozen, fully fine-tuned, and our small network from scratch. These are real training runs, not forward passes. Curves are in MLflow and `history.json`. Validation EPE is noisy, because a few pairs dominate the mean (section 9). |

What Phase 6 does **not** contain:
- an end-to-end learned multi-view stereo model. Section 13's reconstruction is assembled from learned *two-view* depth maps fused with the Phase 4 engine. MVSNet and DUSt3R/MASt3R were assessed on paper only (`docs/theory/learned_mvs.md`, section 5);
- ETH3D, because its licence was not verified;
- the per-pixel view selection listed in the Phase 5 brief. It was never implemented in Phase 5 and remains missing.

## 1. Scientific objectives

1. Measure whether learned feature matching (SuperPoint, LightGlue) improves matching and SfM on our exact-ground-truth scenes, compared with Phase 3 (SIFT/ORB + ratio test).
2. Measure learned stereo (RAFT-Stereo) against the Phase 4/5 classical methods (block matching, SGM, OpenCV SGBM, PatchMatch). Report accuracy *and* coverage, by surface type, on synthetic data with exact ground truth and on real data (Middlebury).
3. Fine-tune a pretrained network on our synthetic data, and train a small network from scratch. Test whether fine-tuning improves generalisation (unseen geometry, unseen texture, real data) or only adapts the model to its training domain.
4. Measure robustness to controlled degradations, in physical units.
5. Measure the computational cost (latency, memory), on stated hardware.
6. Use learned depth in the multi-view reconstruction pipeline and compare it with classical stereo and Phase 5 PatchMatch, with true and with SfM poses.

## 2. Mathematical principles

The derivations are in the theory documents. Each one separates the authors' methods from our implementation:

| Document | Contents |
|---|---|
| `docs/theory/learned_features.md` | SuperPoint: shared encoder, 65-channel detector head with dustbin, descriptor interpolation, homographic adaptation, losses; comparison with SIFT (sub-pixel accuracy) |
| `docs/theory/learned_matching.md` | LightGlue: rotary relative positional encoding, self/cross-attention, dual softmax with matchability, adaptive depth and width |
| `docs/theory/deep_stereo.md` | disparity/depth geometry, sign convention, RAFT-Stereo (correlation pyramid, multilevel ConvGRU, convex upsampling), the sequence loss, masks, mixed precision, our small network |
| `docs/theory/learned_mvs.md` | plane sweep with differentiable homographies, variance cost volume, soft-argmin, step-by-step correspondence between classical and learned MVS, feasibility of MVSNet and DUSt3R/MASt3R |

The key relation for this report is `d = u_L − u_R = f·B / Z` (+ `doffs` if the principal points differ). A disparity error `δd` becomes a depth error `δZ ≈ Z² δd / (f·B)`. On the 900 generated pairs, the dataset generator checks this equation against exact transfer of every pixel: the maximum discrepancy is 1.5 × 10⁻⁵ px.

## 3. Implemented modules

| Module | Contents | Needs PyTorch |
|---|---|---|
| `mv3d.datasets.stereo_synthetic` | rectified pairs rendered from the Phase 3 exact renderer: disparity, depth, validity and occlusion masks (exact ray casting), texture classes, face ids | no |
| `mv3d.datasets.degradations` | noise, motion blur, defocus, exposure, JPEG, vertical shift, yaw calibration error | no |
| `mv3d.stereo.reproject` | rectified depth back to the original camera (exact on planes: interpolation of inverse depth) | no |
| `mv3d.neural.features.lightglue` | wrappers for SuperPoint / SIFT + LightGlue, returning the package's `Features` / matches | yes |
| `mv3d.neural.stereo.raft_stereo` | adapter for the authors' RAFT-Stereo: build, checkpoint loading, sign convention, AMP patch | yes |
| `mv3d.neural.stereo.inference` | `StereoPredictor` (padding, AMP, synchronised timing) | yes |
| `mv3d.neural.stereo.tiny` | our small stereo network (section 4) | yes |
| `mv3d.neural.training` | dataset, augmentations, sequence loss, checkpointing, trainer with MLflow logging | yes |
| `mv3d.sfm.pipeline` | (changed) optional `extractor` / `matcher` hooks; the default path is unchanged | no |

**Scripts:**
- `scripts/prepare_neural_dataset.py`, `scripts/train_stereo.py`, `scripts/fetch_neural_assets.py`, `scripts/make_phase6_figures.py`;
- `scripts/evaluate_stereo.py` → `experiments/phase6_stereo.py`;
- `scripts/reconstruct_neural.py` → `experiments/phase6_reconstruction.py`;
- `experiments/phase6_matching.py`.

**Configs:** `configs/phase6.yaml` (experiments), `configs/neural_stereo.yaml` (models, classical settings), `configs/training.yaml` (runs).

**Optional dependencies.** PyTorch, MLflow, kornia and LightGlue are optional (`pip install .[neural]` or `requirements/neural-py311.txt`). The classical pipeline and all Phase 0–5 tests run without them. This was tested by blocking the imports (section 18).

**Third-party code and weights.** These are fetched by `scripts/fetch_neural_assets.py` into the git-ignored `third_party/` and are never committed.

| Asset | Licence (verified from the source) | Pinned version |
|---|---|---|
| RAFT-Stereo code and checkpoints (Princeton VL) | MIT | commit `6e93ed2`, `models.zip` (202 MB) |
| LightGlue code and weights (CVG, ETH) | Apache-2.0 | commit `5a650c4` |
| SuperPoint weights and `superpoint.py` (Magic Leap) | **academic or non-profit non-commercial research use only** | as distributed with LightGlue |
| Middlebury 2014 / MiddEval3 training Q | "permission to use and publish", citation requested | 15 pairs |
| ETH3D two-view | **not found → not downloaded (pending)** | — |

## 4. Neural network architectures

* **SuperPoint + LightGlue** (authors' weights, inference only): see the theory documents. Images are processed at native resolution (`resize=None`), with at most 4000 keypoints and the default LightGlue settings (9 layers, `depth_confidence` 0.95, `width_confidence` 0.99, `filter_threshold` 0.1).
* **RAFT-Stereo** (authors' code and weights): feature encoder (instance norm, 256-d, 1/4 resolution) → full 1D correlation volume → 4-level pyramid → three ConvGRUs (1/4, 1/8, 1/16) → convex upsampling. The authors' default configuration was used: 32 iterations at inference, 22 in training, mixed precision.
* **Our small network** (`TinyStereo`): shared encoder at 1/4 resolution (48 channels) → correlation over 48 quarter-resolution disparities (192 px) → 2D U-Net regularisation → soft-argmax → ×4 bilinear upsampling. It is not a reimplementation of a published network.

## 5. Dataset construction and splits

`stereo_v1` (`scripts/prepare_neural_dataset.py`) has 900 rectified 640 × 480 pairs: 300 scenes with 3 rigs each. Generation took 274 s with 12 workers and produced 1.49 GiB.

* **Scenes:** textured boxes, slabs and planes on a ground plane (Phase 3 renderer). Each face gets one of four texture classes: textured / weak / uniform / repeated, with probabilities 0.55/0.15/0.15/0.15; the ground is never uniform.
* **Rigs:** focal length 600–900 px, distance 2.5–6 m, baseline 0.05–0.30 m, random orientation. Photometric changes: blur σ 0–1 px, right-image gain 0.9–1.1, noise 0.5–3 DN.
* **Masks:** `valid` = surface pixel whose point is visible in the right image (exact ray casting); `occluded` = surface pixel without a correspondence. Supervision and the "all" metrics use `valid`; occluded pixels are evaluated separately.
* **Splits by scene seed:**

  | Split | Scenes | Pairs |
  |---|---|---|
  | train | 200 | 600 |
  | val | 20 | 60 |
  | test | 40 | 120 |
  | test_geometry | 20 | 60 |
  | test_texture | 20 | 60 |

  - `test_geometry` uses shape and size ranges outside the training ones.
  - `test_texture` uses texture generators not used in training.
  - The script refuses to write if any two splits share a scene seed or a texture hash.
  - Median fraction of textureless surface pixels: 0.58 (train), 0.62 (test), 0.17 (test_texture).
* **Real data:** Middlebury MiddEval3 training set, quarter resolution (15 pairs), metrics on non-occluded pixels. The network input is grey replicated to 3 channels, as for the synthetic data. A colour (RGB) variant was run for the pretrained RAFT-Stereo, with no meaningful difference (EPE 0.920 vs 0.907 px).

## 6. Hardware configuration

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, driver 617.71, sm_120 |
| CPU | Intel i7-13650HX (14 cores / 20 threads), 31.7 GB RAM |
| OS | Windows 11 Pro, native (no WSL) |
| Software | Python 3.11.9, PyTorch 2.14.1+cu130, NumPy 2.4.6, OpenCV 5.1.0 (headless), MLflow 3.18.2 |

The binding constraint was the Windows commit limit (about 39–48 GB, page file included). One RAFT training process (about 9.6 GB including data-loader workers) together with a 6-process CPU pool exceeded it once, causing a `BrokenProcessPool`. Classical evaluations were then run with 2–3 workers.

## 7. Model training methodology

`scripts/train_stereo.py --run <name>` (configuration `configs/training.yaml`). RAFT-Stereo fine-tuning follows the authors' `train_stereo.py` and their published Middlebury fine-tuning command (verified in the pinned repository):

| Setting | Authors (Middlebury fine-tune) | Ours |
|---|---|---|
| initial checkpoint | `raftstereo-sceneflow.pth` | same |
| optimiser | AdamW, eps 1e-8, wd 1e-5 | same |
| learning rate / schedule | 2e-5, OneCycle (1 % warm-up, linear) | same |
| steps / batch | 4000 / 2 | same |
| crop | 384 × 1000 | **320 × 512** (our images are 480 × 640) |
| spatial scale | 2^U(−0.2, 0.4) | same |
| iterations train / val | 22 / 32 | same |
| loss | sequence L1, γ = 0.9 (rescaled), max disparity 700 | same |
| clipping, AMP, frozen BN | 1.0, yes, yes | same |
| photometric augmentation | saturation 0–1.4 (colour) | per-image gain/offset/gamma/noise (grey) |

* **Runs:**
  - `raft_ft_frozen_encoder`: feature encoder `fnet` frozen (1 066 848 parameters frozen, 10 049 328 trained).
  - `raft_ft_full`: all 11 116 176 parameters trained.
  - `tiny_scratch`: our network, 495 424 parameters, learning rate 1e-3, batch 4. This is our own choice with no reference.
* **Model selection:** validation every 500 steps on the 60 validation pairs (full resolution, 32 iterations). The best validation EPE is kept as `best.pth`, and **that checkpoint is evaluated**. The validation numbers in section 11 are therefore optimistic; the test splits are the unbiased evaluation.
* **Tracking:** MLflow (`outputs/mlflow/mlflow.db`, experiment `phase6_stereo`). Each run logs 31–32 parameters, including the git commit, dataset version, pair counts and the RAFT-Stereo commit. It also logs 3656 metric points per run (loss, EPE, bad-1/2/3, gradient norm, learning rate, GPU memory every 10 steps; validation every 500 steps) and `history.json`.

## 8. Trainable parameter counts

| Model | Total | Trainable during fine-tuning | Checkpoint |
|---|---|---|---|
| RAFT-Stereo | 11 116 176 | 10 049 328 (frozen encoder) / 11 116 176 (full) | 42.5–42.6 MiB |
| TinyStereo (ours) | 495 424 | 495 424 | 1.9 MiB |
| SuperPoint / LightGlue | not counted (inference only) | — | — |

## 9. Actual training curves and validation results

All three runs **completed 4000 steps**. Figure: `docs/figures/phase6/training_curves.png`.

| Run | Train loss (first → last log) | Train EPE (first → last log, px) | Validation EPE at steps 0, 500, …, 4000 (px) | Best (step) | Wall clock | Peak GPU |
|---|---|---|---|---|---|---|
| frozen encoder | 30.0 → 2.67 | 1.36 → 0.137 | 1.895, 0.395, 0.400, 0.456, 0.285, 0.484, 0.480, 0.444, 0.441 | 0.285 (2000) | 3772 s | 4576 MB |
| full | 29.8 → 2.16 | 1.35 → 0.109 | 1.895, 0.313, 0.413, 0.398, 0.427, 0.453, 0.318, 0.223, 0.250 | 0.223 (3500) | 20 416 s ¹ | 6203 MB |
| small network | 34.8 → 1.17 | 34.8 → 1.17 | 50.9, 1.94, 1.60, 1.50, 1.24, 1.21, 1.11, 1.05, 1.005 | 1.005 (4000) | 612 s | 580 MB |

¹ The wall clock includes about 4 h 29 min when the laptop was asleep (Windows event log: 19:20–22:21 and 22:21–23:49). Training resumed after waking and was not restarted. The compute time is therefore about 4300 s, slowed by the classical evaluations running at the same time.

**Why the RAFT validation curve is noisy.** The mean validation EPE is dominated by very few pairs:

| Model | Median per-pair EPE (val) | Mean | Mean without the worst 3 pairs | Worst pair |
|---|---|---|---|---|
| pretrained | 0.125 | 1.568 | 0.234 | s700006_r1: 62.5 px |
| frozen encoder (best) | 0.072 | 0.310 | 0.099 | s700018_r1: 5.96 px |
| full (best) | 0.064 | 0.224 | 0.084 | s700018_r2: 5.20 px |

The training loss decreases smoothly. The validation mean moves by ±0.1–0.2 px between checkpoints because a single pair with a repeated texture changes by several pixels. Checkpoint selection on such a mean is itself noisy; see section 16.

## 10. Classical versus neural comparison (Experiments A and C)

Test split (120 pairs; PatchMatch on 24 of them, at about 43 s per pair). Values are means over pairs. "bad-3 incl. missing" counts pixels without an estimate as errors, so a method cannot look accurate by rejecting difficult pixels.

| Method | Coverage | EPE (px) | bad-1 | bad-3 | **bad-3 incl. missing** | depth AbsRel | time / pair |
|---|---|---|---|---|---|---|---|
| ZNCC block matching | 0.692 | 14.00 | 0.356 | 0.328 | 0.533 | 0.214 | 3.7 s CPU |
| SGM census | 0.739 | 1.546 | 0.301 | 0.099 | 0.325 | 0.066 | 7.9 s CPU ² |
| SGM ZNCC | 0.832 | 4.296 | 0.171 | 0.099 | 0.235 | 0.116 | 10.6 s CPU ² |
| OpenCV SGBM | 0.644 | 2.324 | 0.153 | 0.056 | 0.387 | 0.081 | 0.47 s CPU ² |
| PatchMatch (Phase 5, 24 pairs) | 0.706 | 4.191 | 0.189 | 0.096 | 0.352 | 0.095 | 43 s CPU ² |
| RAFT-Stereo pretrained | 1.000 | 0.235 | 0.025 | 0.011 | 0.011 | 0.007 | 0.43 s GPU ² |
| RAFT-Stereo Middlebury ckpt | 1.000 | 0.717 | 0.035 | 0.018 | 0.018 | 0.013 | 0.43 s GPU ² |
| RAFT-Stereo FT, frozen encoder | 1.000 | 0.246 | 0.014 | 0.008 | 0.008 | 0.006 | 0.44 s GPU ² |
| RAFT-Stereo FT, full | 1.000 | 0.264 | 0.013 | 0.008 | 0.008 | 0.007 | 0.43 s GPU ² |
| small network (ours) | 1.000 | 0.995 | 0.172 | 0.058 | 0.058 | 0.028 | 0.07 s GPU ² |

² Times measured inside the evaluation loop, with other jobs running at the same time. They indicate relative cost only; the controlled latency measurement is in section 14.

**By surface class** (test split; EPE px / bad-3 incl. missing / coverage). Figure: `stereo_regions.png`.

| Method | textured | weak | uniform | repeated | discontinuity | slanted ≥ 60° | occluded |
|---|---|---|---|---|---|---|---|
| SGM census | 0.76/0.184/0.84 | 2.15/0.447/0.64 | 2.62/0.526/0.59 | 0.77/0.095/0.92 | 1.61/0.263/0.83 | 1.22/0.261/0.79 | 28.8/0.948/0.45 |
| SGM ZNCC | 1.87/0.123/0.91 | 6.27/0.378/0.72 | 7.98/0.375/0.74 | 1.05/0.092/0.94 | 2.01/0.215/0.91 | 3.02/0.191/0.86 | 28.0/0.948/0.41 |
| OpenCV SGBM | 0.60/0.274/0.73 | 4.17/0.407/0.60 | 2.34/0.357/0.66 | 1.09/0.230/0.74 | 1.72/0.367/0.72 | 1.78/0.344/0.69 | 9.25/0.955/0.11 |
| PatchMatch (24 pairs) | 1.26/0.166/0.86 | 7.10/0.476/0.61 | 4.18/0.395/0.65 | 0.68/0.090/0.95 | 4.53/0.241/0.96 | 3.82/0.255/0.81 | 19.7/0.952/0.28 |
| RAFT pretrained | 0.10/0.002/1 | 0.28/0.012/1 | 0.92/0.082/1 | 0.55/0.028/1 | 0.72/0.048/1 | 0.29/0.016/1 | 1.07/0.070/1 |
| RAFT FT full | 0.07/0.002/1 | 0.18/0.006/1 | 0.43/0.030/1 | 0.68/0.028/1 | 0.43/0.028/1 | 0.25/0.011/1 | 1.03/0.060/1 |
| small network | 0.57/0.025/1 | 1.27/0.079/1 | 1.44/0.107/1 | 1.15/0.056/1 | 2.08/0.177/1 | 1.08/0.051/1 | 5.11/0.387/1 |

**Textureless proportion (Experiment C).** The per-pair fraction of textureless surface pixels varies naturally across the 240 test pairs of the three test splits, from 0.005 to 0.965. Binning by it gives the following medians over pairs. This is a stratified analysis of natural variation, not a controlled sweep.

| bad-3 incl. missing | < 0.25 (53 pairs) | 0.25–0.5 (28) | 0.5–0.75 (112) | ≥ 0.75 (47) |
|---|---|---|---|---|
| SGM census | 0.048 | 0.159 | 0.350 | 0.420 |
| SGM ZNCC | 0.054 | 0.134 | 0.152 | 0.240 |
| OpenCV SGBM | 0.274 | 0.280 | 0.332 | 0.453 |
| PatchMatch (24 pairs: 0/4/14/6) | — | 0.214 | 0.291 | 0.564 |
| RAFT pretrained | 0.002 | 0.002 | 0.002 | 0.001 |
| RAFT FT full | 0.001 | 0.001 | 0.001 | 0.001 |
| small network | 0.020 | 0.024 | 0.034 | 0.033 |

Classical errors grow steadily with the textureless proportion; RAFT-Stereo's do not. The learned networks fill uniform regions from context, which a windowed matching cost cannot do. On *repeated* textures, the classical SGM methods and PatchMatch remain competitive in EPE (0.68–1.09 px vs 0.55–0.68 px for RAFT-Stereo).

**Real data (Middlebury, 15 pairs, quarter resolution, non-occluded pixels; means over pairs).**

| Method | Coverage | EPE (px) | bad-1 | bad-2 | bad-3 incl. missing |
|---|---|---|---|---|---|
| ZNCC block matching | 0.786 | 5.237 | 0.286 | 0.236 | 0.381 |
| SGM census | 0.889 | 1.197 | 0.145 | 0.088 | 0.169 |
| SGM ZNCC | 0.883 | 2.049 | 0.212 | 0.143 | 0.216 |
| OpenCV SGBM | 0.830 | 1.743 | 0.139 | 0.100 | 0.237 |
| RAFT pretrained (grey) | 1.000 | 0.907 | 0.134 | 0.073 | 0.051 |
| RAFT pretrained (RGB) | 1.000 | 0.920 | 0.131 | 0.074 | 0.053 |
| RAFT FT, frozen encoder | 1.000 | 0.871 | 0.134 | 0.072 | 0.049 |
| RAFT FT, full | 1.000 | 1.053 | 0.156 | 0.086 | 0.060 |
| small network | 1.000 | 4.420 | 0.486 | 0.310 | 0.233 |

The RAFT-Stereo Middlebury checkpoint was trained on these images, so it is excluded from this table.

### 10a. Learned feature matching

`experiments/phase6_matching.py`: the three Phase 3 scenes (seeds 3000–3002), 32 views each, exact ground truth. A match is correct if it lies within 2 px of the exact transfer. Values are medians over the 3 scenes. Figure: `matching.png`.

| Method | Keypoints / image | Precision 22.5° / 45° / 90° | Recall 22.5° / 45° / 90° | Correct verified / pair 22.5° / 90° | Pairs verified 67.5° / 90° | Median residual (px) |
|---|---|---|---|---|---|---|
| SIFT + ratio (Phase 3) | 961 | 0.750 / 0.437 / 0.132 | 0.518 / 0.200 / 0.080 | 139 / 2.8 | 0.25 / 0.125 | 0.47 |
| ORB + ratio | 2651 | 0.756 / 0.478 / 0.138 | 0.214 / 0.065 / 0.017 | 193 / 4.9 | 0.28 / 0.125 | 0.82 |
| SIFT + LightGlue | 1671 | 0.825 / 0.676 / 0.400 | 0.933 / 0.813 / 0.186 | 518 / 26.5 | 0.91 / 0.66 | 0.63 |
| SIFT + LightGlue, −0.25 px | 1671 | 0.826 / 0.678 / 0.405 | 0.934 / 0.814 / 0.186 | 518 / 26.6 | 0.91 / 0.66 | 0.61 |
| SuperPoint + LightGlue | 1091 | 0.720 / 0.598 / 0.210 | 0.900 / 0.666 / 0.089 | 422 / 13.9 | 0.94 / 0.84 | 0.88 |

| SfM (32 views) | Registered (min of 3 scenes) | Rotation error median (deg) | Centre error median (mm) | Points | Points within 5 mm | Reprojection RMS (px) |
|---|---|---|---|---|---|---|
| SIFT + ratio | 1.00 | 0.054 | 3.1 | 3602 | 0.783 | 0.318 |
| SIFT + LightGlue | 1.00 | 0.066 | 3.8 | 3850 | 0.568 | 0.432 |
| SIFT + LightGlue, −0.25 px | 1.00 | 0.057 | 3.8 | 3843 | 0.569 | 0.433 |
| SuperPoint + LightGlue | **0.38** | 0.117 | 7.0 | 1271 | 0.353 | 0.448 |

**SIFT localisation correction (reassessment requested in the brief).**
- **Phase 3:** OpenCV SIFT positions were measured to be offset by +0.25 px, and the Phase 3 pipeline corrects for it.
- **LightGlue's SIFT front-end:** it returns OpenCV positions unchanged.
- **Evaluation:** we evaluate it with and without the correction. It is **not** applied by default.
- **Effect:** with the correction, the mean residual of correct matches drops from (+0.061, −0.029) px to (+0.006, +0.002) px at 22.5°. The median rotation error drops from 0.066° to 0.057°; the centre error is unchanged.
- **Conclusion:** the bias is confirmed for this front-end too. The correction is small but measurable, so it remains a documented option rather than an automatic one.

## 11. Pretrained versus fine-tuned (Experiment B)

| Split | Pretrained: mean EPE / median per-pair EPE / bad-1 | FT frozen encoder | FT full |
|---|---|---|---|
| val (training domain; used for checkpoint selection) | 1.568 / 0.125 / 0.043 | 0.310 / 0.072 / 0.017 | 0.224 / 0.064 / 0.010 |
| test (unseen scenes, same generator) | 0.235 / 0.124 / 0.025 | 0.246 / 0.078 / 0.014 | 0.264 / 0.067 / 0.013 |
| test_geometry (unseen shapes) | 0.437 / 0.117 / 0.047 | 1.054 / 0.086 / 0.051 | 0.445 / 0.072 / 0.027 |
| test_texture (unseen textures) | 0.144 / 0.078 / 0.014 | 0.142 / 0.072 / 0.013 | 0.102 / 0.070 / 0.011 |
| Middlebury (real) | 0.907 / — / 0.134 | 0.871 / — / 0.134 | 1.053 / — / 0.156 |

Figure: `finetune.png`.

**Findings:**
1. **Typical pairs improve on every synthetic split,** including unseen geometry and unseen textures: the median per-pair EPE falls by 8–46 %. With full fine-tuning, bad-1 falls by 21–48 %. With the frozen encoder, bad-1 rises on unseen geometry (0.047 → 0.051).
2. **Fine-tuning creates large failures on repeated textures.**

   | Pair | Repeated-texture share | Pretrained EPE | Frozen encoder | Full |
   |---|---|---|---|---|
   | test s800039_r0 | 62 % of surface | 4.11 px | 13.9 px | 17.8 px |
   | test_geometry s810004_r1 | 90 % | 1.78 px | 40.8 px | 20.0 px |

   On the repeated-texture pixels of those pairs, the fine-tuned EPE is 22–46 px, consistent with locking onto a wrong period. The authors' Middlebury checkpoint stays at 0.2–0.4 px on the same pairs. Because of these few pairs, the *mean* EPE on the test split does not improve.
3. **Real data.** Fine-tuning on our synthetic data *did not* improve Middlebury: full fine-tuning is worse (EPE +16 %, bad-1 +16 %), and the frozen encoder is within ±4 % of the pretrained model. This is consistent with adaptation to the training domain rather than better generalisation.

**Interpretation (hypothesis, not tested).**
- Our repeated textures come from a few periodic generators. Training on them may have taught the network to trust periodic correlation peaks.
- Freezing the encoder limits but does not prevent this.

The data would allow testing it with a run without repeated textures, or with more varied periods; this was not done.

## 12. Robustness (Experiment D)

12 test pairs per level (4 for the baseline sweep, which re-renders rig 0 of each scene). Means over pairs. Figure: `robustness.png`.

| Degradation (unit) | Level | SGM census | OpenCV SGBM | RAFT pretrained | RAFT FT full | small network |
|---|---|---|---|---|---|---|
| none | — | 1.19 / 0.318 | 1.67 / 0.369 | 0.117 / 0.002 | 0.068 / 0.002 | 0.57 / 0.028 |
| Gaussian noise σ (DN) | 10 | 4.54 / 0.546 | 4.79 / 0.581 | 0.98 / 0.101 | 0.165 / 0.003 | 1.28 / 0.109 |
| | 20 | 9.41 / 0.638 | 7.58 / 0.659 | **61.1 / 0.261** | 0.50 / 0.029 | 2.50 / 0.211 |
| horizontal motion blur (px) | 15 | 2.23 / 0.303 | 1.25 / 0.366 | 0.35 / 0.020 | 0.15 / 0.007 | 0.62 / 0.032 |
| defocus radius (px) | 4 | 0.86 / 0.204 | 1.18 / 0.355 | 0.20 / 0.010 | 0.10 / 0.003 | 0.62 / 0.033 |
| right/left gain | 0.25 | 1.31 / 0.332 | **11.6 / 0.716** | 0.135 / 0.003 | 0.085 / 0.002 | 1.21 / 0.077 |
| JPEG quality | 30 | 1.80 / 0.308 | 2.58 / 0.421 | 1.06 / 0.085 | 0.43 / 0.033 | 0.98 / 0.066 |
| | 10 | 2.46 / 0.386 | 5.46 / 0.529 | 4.28 / 0.241 | 1.36 / 0.153 | 3.37 / 0.196 |
| vertical shift of the right image (px) | 1 | 1.89 / 0.434 | 2.40 / 0.415 | 0.15 / 0.003 | 0.12 / 0.002 | 1.86 / 0.167 |
| | 3 | 8.67 / 0.791 | 8.91 / 0.774 | 0.92 / 0.028 | **1.56 / 0.140** | 8.82 / 0.574 |
| yaw calibration error (deg) | 0.1 | 1.92 / 0.338 | 2.60 / 0.370 | 1.29 / 0.002 | 1.31 / 0.001 | 1.45 / 0.037 |
| | 0.5 | 6.49 / 0.970 | 7.52 / 0.994 | 6.45 / 0.999 | 6.47 / 0.999 | 6.20 / 0.960 |
| baseline (m) | 0.05 | 1.11 / 0.317 | 0.83 / 0.308 | 0.111 / 0.000 | 0.044 / 0.000 | 0.41 / 0.002 |
| | 0.4 | 1.54 / 0.368 | 2.58 / 0.435 | 0.164 / 0.003 | 0.123 / 0.004 | 1.39 / 0.094 |

Each cell is EPE (px) / bad-3 incl. missing.

* **Noise.** The pretrained RAFT-Stereo fails catastrophically at σ = 20 DN: the mean EPE of 61 px comes from a few pairs where whole regions are wrong. The fine-tuned model, trained with noise augmentation, does not.
* **Exposure.** OpenCV SGBM's cost is not invariant to gain and collapses (bad-3 incl. missing 0.37 → 0.72). Census-based SGM is invariant. The learned models are almost unaffected.
* **Rectification error (vertical shift).** All methods assume equal rows. The 1D correlation of RAFT-Stereo tolerates up to about 1 px. Fine-tuning on perfectly rectified data *reduced* this tolerance (3 px: 1.56 vs 0.92 px EPE), because our augmentation has no vertical jitter. The small network has a single, unregularised cost volume and fails like the classical methods.
* **Yaw calibration error** adds a nearly constant disparity offset `≈ f·tan θ` (about 6.5 px at 0.5°, f ≈ 750 px). It is invisible in the images. Every method, learned or not, reports the wrong disparity by that amount. This is a calibration problem, not a matching problem.
* **Baseline.** Larger baselines increase disparity and occlusion. SGBM degrades the most; RAFT-Stereo stays below 0.2 px EPE.
* **Surface inclination** is covered by the "slanted ≥ 60°" region in section 10.

## 13. End-to-end reconstruction results

`experiments/phase6_reconstruction.py`: the two Phase 4/5 scenes (seeds 4000 and 4001, 32 views each), so the comparison with Phase 5 PatchMatch is **paired, scene by scene**. The pipeline for every view and every stereo method:
1. Choose one partner view: the first source of `select_sources(…, 8)` whose rectification does not swap the cameras.
2. Rectify the pair (Phase 4).
3. Compute the disparity, either with the stereo method directly (classical) or after shifting the right image by the lower bound of the sparse-point disparity range (learned).
4. Convert to depth and reproject it into the original view, exactly (`mv3d.stereo.reproject`).
5. Fuse all 32 depth maps with the Phase 4 engine, at Phase 5 settings, with the 4 nearest views for the consistency check.

**This is a reconstruction assembled from learned two-view depth maps, not an end-to-end learned MVS model.** Poses are either the ground truth or the Phase 3 SfM result (32/32 cameras registered in both scenes, aligned by the Phase 2 Sim(3)).

Fused cloud, at least 2 agreeing views. Values are scene 0 / scene 1. Figures: `reconstruction.png`, `reconstruction_clouds.png`.

| Method | Poses | F@1 mm | F@2 mm | F@5 mm | F@10 mm | P@5 | R@5 | accuracy median (mm) | completeness mean (mm) | Chamfer (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| SGM census | true | 0.074 / 0.074 | 0.285 / 0.286 | 0.581 / 0.584 | 0.704 / 0.702 | 0.869 / 0.872 | 0.436 / 0.439 | 1.95 / 1.94 | 38.5 / 44.6 | 41.2 / 47.3 |
| OpenCV SGBM | true | 0.085 / 0.088 | 0.300 / 0.309 | 0.546 / 0.558 | 0.632 / 0.639 | 0.840 / 0.850 | 0.404 / 0.415 | 1.82 / 1.76 | 108.5 / 123.2 | 111.4 / 126.0 |
| RAFT pretrained | true | 0.233 / 0.235 | 0.605 / 0.600 | 0.877 / 0.873 | 0.933 / 0.938 | 0.954 / 0.947 | 0.812 / 0.810 | 0.99 / 0.98 | 10.4 / 9.8 | 12.6 / 11.8 |
| RAFT FT full | true | 0.172 / 0.173 | 0.553 / 0.554 | **0.922 / 0.926** | **0.971 / 0.970** | 0.950 / 0.954 | **0.896 / 0.899** | 1.47 / 1.47 | **4.8 / 5.4** | **7.8 / 8.1** |
| Phase 5 PatchMatch | true | — | **0.723 / 0.709** | 0.902 / 0.881 | — | 0.950 / 0.952 | 0.858 / 0.820 | — | — | — |
| SGM census | SfM | 0.056 / 0.068 | 0.256 / 0.276 | 0.576 / 0.581 | 0.702 / 0.699 | 0.855 / 0.867 | 0.434 / 0.436 | 2.11 / 2.00 | 38.7 / 44.4 | 41.5 / 47.2 |
| OpenCV SGBM | SfM | 0.061 / 0.079 | 0.267 / 0.299 | 0.541 / 0.556 | 0.630 / 0.639 | 0.832 / 0.849 | 0.400 / 0.413 | 2.01 / 1.82 | 107.8 / 123.3 | 110.8 / 126.1 |
| RAFT pretrained | SfM | 0.160 / 0.198 | 0.552 / 0.564 | 0.878 / 0.867 | 0.936 / 0.934 | 0.952 / 0.948 | 0.814 / 0.799 | 1.23 / 1.12 | 10.9 / 11.1 | 13.3 / 13.0 |
| RAFT FT full | SfM | 0.102 / 0.167 | 0.377 / 0.559 | 0.876 / **0.917** | **0.967 / 0.967** | 0.899 / 0.947 | **0.855 / 0.889** | 2.25 / 1.43 | **5.4 / 5.5** | **9.1 / 8.3** |
| Phase 5 PatchMatch | SfM | — | **0.587 / 0.658** | **0.889** / 0.873 | — | 0.941 / 0.948 | 0.842 / 0.809 | — | — | — |

Phase 5 values are from `outputs/experiments/phase5/results.csv`: same scenes and fusion settings; "—" = not reported there.

**Requiring 1 or 3 agreeing views** (F@5, scene 0 / 1, true poses):
- 1 view: SGM census 0.622 / 0.622, RAFT pretrained 0.868 / 0.862, RAFT FT 0.901 / 0.897.
- 3 views: SGM census 0.446 / 0.451, RAFT pretrained 0.763 / 0.749, RAFT FT 0.794 / 0.810.

**Per-view depth maps before fusion** (true poses, all 32 views; scene 0 / 1):

| Method | Coverage of surface pixels | Within 2 mm | Within 5 mm | Median error (mm) | Background pixels given a depth |
|---|---|---|---|---|---|
| SGM census | 0.565 / 0.559 | 0.093 / 0.091 | 0.208 / 0.209 | 7.4 / 7.7 | 0.222 / 0.223 |
| OpenCV SGBM | 0.483 / 0.479 | 0.103 / 0.101 | 0.207 / 0.213 | 6.7 / 6.6 | 0.070 / 0.070 |
| RAFT pretrained | 0.948 / 0.948 | 0.295 / 0.296 | 0.498 / 0.480 | 4.3 / 4.7 | 0.864 / 0.864 |
| RAFT FT full | 0.949 / 0.949 | 0.261 / 0.261 | 0.527 / 0.493 | 4.3 / 4.6 | 0.864 / 0.864 |

**Findings:**
1. **Learned two-view depth beats classical two-view depth in this pipeline by a wide margin:** F@5 0.87–0.93 vs 0.54–0.58. The main reason is completeness: the mean completeness distance is 5–11 mm vs 38–123 mm.
2. **Fine-tuned RAFT-Stereo vs Phase 5 multi-view PatchMatch:**
   - The fine-tuned model is more *complete* (R@5 0.90 vs 0.82–0.86), so with true poses it has the best F@5 and F@10.
   - It is less *accurate* at fine tolerances: F@2 0.55 vs 0.71–0.72. PatchMatch fits a slanted plane to each pixel with multi-view photo-consistency; one learned two-view estimate per view does not reach that precision.
   - With SfM poses the ordering at 5 mm is split: scene 0 PatchMatch 0.889 vs RAFT FT 0.876; scene 1 RAFT FT 0.917 vs 0.873.
3. **Pretrained vs fine-tuned:** fine-tuning increases completeness (R@5 0.81 → 0.90) but lowers precision at 1–2 mm (F@1 0.23 → 0.17). In the per-view maps, the share within 2 mm also drops (0.295 → 0.261). The cause was not investigated.
4. **Background:** learned stereo assigns a depth to 86 % of background pixels (the networks always return a disparity). These estimates are removed by the multi-view consistency check, as the precision values show; the classical methods reject most background pixels themselves.
5. **SfM poses** cost little, except for fine-tuned RAFT on scene 0 (F@2 0.553 → 0.377, F@5 0.922 → 0.876). The other methods lose 0.00–0.05 F@5.

**Timing** (per scene, 32 views): disparity 12–21 s for RAFT-Stereo (GPU) vs 5–6 s for SGBM and about 125 s for SGM census (CPU); fusion 3–12 s. One SGM census timing (scene 0, true poses: 16 363 s) includes the time the laptop was asleep and is not a valid measurement; the other three SGM census runs took 123–129 s.

## 14. Runtime and memory analysis (Experiment E)

`experiments/phase6_stereo.py --only timing`, run **alone**, with no other job on the machine.
- **Input:** one 640 × 480 pair (`test/s800000_r0`); disparity range 0–192 for the classical methods.
- **GPU (RTX 5070 Laptop, PyTorch 2.14.1 + CUDA 13.0, mixed precision):** 3 warm-up runs, then 20 timed repeats with `torch.cuda.synchronize()` around each.
- **CPU (i7-13650HX):** 1 warm-up, then 3 repeats.
- **PatchMatch:** a single run using all CPU threads.

*Latency* is the end-to-end time from uint8 images to a disparity array in host memory; *inference* is the network call only. CPU and GPU numbers are measured on different devices and must be read as such.

| Method | Device | Latency median (s) | Latency p95 (s) | Inference median / p95 (s) | Peak GPU memory (MiB) | Parameters | Checkpoint (MiB) |
|---|---|---|---|---|---|---|---|
| ZNCC block matching | CPU | 2.327 | 2.356 | — | — | — | — |
| SGM census | CPU | 4.785 | 4.816 | — | — | — | — |
| SGM ZNCC | CPU | 5.359 | 5.471 | — | — | — | — |
| OpenCV SGBM | CPU | 0.239 | 0.246 | — | — | — | — |
| PatchMatch (Phase 5, 1 run) | CPU, all threads | 11.81 | — | — | — | — | — |
| RAFT-Stereo, 32 iterations (pretrained) | GPU | 0.351 | 0.357 | 0.337 / 0.343 | 565 | 11 116 176 | 42.6 |
| RAFT-Stereo, 32 iterations (FT full) | GPU | 0.347 | 0.362 | 0.337 / 0.349 | 565 | 11 116 176 | 42.5 |
| RAFT-Stereo (pretrained) | CPU | 15.01 | 15.38 | 14.99 / 15.37 | — | 11 116 176 | 42.6 |
| RAFT-Stereo (FT full) | CPU | 14.84 | 15.05 | 14.83 / 15.04 | — | 11 116 176 | 42.5 |
| small network (ours) | GPU | 0.024 | 0.056 | 0.010 / 0.038 | 132 | 495 424 | 1.9 |
| small network (ours) | CPU | 0.146 | 0.160 | 0.135 / 0.148 | — | 495 424 | 1.9 |

Training memory (peak allocated by PyTorch):
- RAFT-Stereo, batch 2, 320 × 512 crops, mixed precision: 4576 MiB with the encoder frozen, 6203 MiB fully trained;
- small network, batch 4: 580 MiB.

Figures: `pareto.png` (accuracy on the test split vs latency), `gpu_memory.png`.

**Observations:**
- On the GPU, RAFT-Stereo is 14× faster than SGM census on the CPU and 1.5× slower than OpenCV SGBM on the CPU, with 29–47× lower bad-3 incl. missing (section 10).
- On the CPU it takes 15 s per pair, about 3× SGM census.
- Our small network takes 24 ms on the GPU and 0.15 s on the CPU, faster than every classical method here, including SGBM (0.24 s). It is more accurate than all of them when missing pixels count as errors (synthetic test split), but not on Middlebury EPE.
- Process memory (RSS) differences were recorded but are not meaningful: they are dominated by allocator caching (some are negative).

## 15. Failure cases

Figure: `failure_cases.png` shows the largest-error test pairs of the fine-tuned and pretrained RAFT-Stereo.

1. **Images dominated by repeated textures, after fine-tuning** (section 11): errors of 20–41 px EPE on whole repeated surfaces.
2. **Strong noise without noise-trained weights:** pretrained RAFT-Stereo at σ = 20 DN (section 12).
3. **Calibration errors:** yaw error is a bias that no stereo matcher can detect (section 12).
4. **Occluded pixels:** every method is wrong there, by construction (no correspondence exists). RAFT-Stereo extrapolates them better (EPE 1.0 px) than the classical methods, which mostly reject them (coverage 0.11–0.45) and are badly wrong where they do not (EPE 9–29 px).
5. **SuperPoint + LightGlue in SfM:** in scene 1, only 38 % of the cameras were registered.
   - In the other two scenes, 94 % and 100 % were registered, but with 2× the rotation error of SIFT.
   - Its keypoints are on the integer pixel grid. The median correct-match residual is 0.88–0.98 px, vs 0.41–0.52 px for SIFT, and track consistency is 0.39 vs 0.79.
   - Many more of its matches are correct, but they are less precise, and the SfM pipeline's thresholds (Phase 3 settings, not retuned) reject them.
6. **Matching at 90° viewpoint change:** every matcher's precision falls below 0.41 (section 10a).

## 16. Limitations

* **Synthetic data:** planar textured polyhedra with ideal pinhole cameras. Real effects such as non-Lambertian surfaces, lens distortion and rolling shutter are absent. Middlebury (15 pairs, quarter resolution) is the only real check. ETH3D was not used, because its licence was not verified.
* **Training budget:** a single 4000-step run per configuration and a single seed. The differences between fine-tuning variants (for example frozen vs full on Middlebury: 0.871 vs 1.053 px) come without run-to-run variance and may not be significant.
* **Checkpoint selection:** done on a 60-pair validation mean dominated by a few pairs (section 9). A median, or a mean with a cap per pair, would select more stably.
* **The fine-tuning failure on repeated textures** is described, but its cause was not tested (section 11).
* **PatchMatch** was evaluated on only 24 test pairs, because it costs about 43 s per pair on the CPU.
* **Timing:** the per-pair times in section 10 were measured with other jobs running at the same time. Only section 14 is a controlled measurement.
* **SuperPoint + LightGlue in SfM** was run with the Phase 3 SfM thresholds, tuned for SIFT. Its poor SfM result may partly come from that. Retuning was not attempted.
* **The reconstruction is assembled from learned two-view stereo, not end-to-end learned MVS.** Per-pixel view selection (Phase 5 brief) remains unimplemented.
* **SuperPoint weights are non-commercial;** results using them are for research only.

## 17. Complete reproduction commands

```powershell
# optional neural dependencies (CUDA 13.0 wheels) and pinned third-party code + RAFT weights
pip install -r requirements/neural-py311.txt --extra-index-url https://download.pytorch.org/whl/cu130
python scripts/fetch_neural_assets.py
# Middlebury MiddEval3 trainingQ: download MiddEval3-data-Q.zip and MiddEval3-GT0-Q.zip from
# https://vision.middlebury.edu/stereo/submit3/ and unzip into data/external/middlebury/

python scripts/prepare_neural_dataset.py                       # 900 pairs, ~5 min, 1.5 GiB
python scripts/train_stereo.py --run raft_ft_frozen_encoder    # ~1 h GPU
python scripts/train_stereo.py --run raft_ft_full              # ~1 h GPU
python scripts/train_stereo.py --run tiny_scratch              # ~10 min GPU
python experiments/phase6_matching.py                          # ~25 min
python experiments/phase6_stereo.py --methods classical --only accuracy --only middlebury --only robustness --workers 3
python experiments/phase6_stereo.py --methods learned --only accuracy --only middlebury --only robustness
python experiments/phase6_stereo.py --only timing              # alone, idle GPU
python experiments/phase6_stereo.py --summarize
python experiments/phase6_reconstruction.py                    # all methods, GT and SfM poses
python scripts/make_phase6_figures.py --gpu
```

`--smoke` (dataset, training) and `--quick` (experiments) run small versions in minutes. In this run, the reconstruction was executed as two jobs (`--methods sgm_census opencv_sgbm` and `--methods raft_sceneflow raft_ft_full`, with separate `--out-dir`) that were then merged. The merged result is identical to a single run, because every scene and every method is seeded independently.

## 18. Test results

`python -m pytest` on the development machine (Windows, PyTorch installed, GPU available): **222 passed** (5 min 27 s; 1 warning from `torch.meshgrid` inside the RAFT-Stereo code). Phase 6 adds 26 tests to the 196 of Phase 5. None of the earlier tests was changed.

`tests/unit/test_stereo_dataset.py`, 16 tests (no PyTorch needed):
- scene determinism;
- the disparity equation against exact transfer, with masks;
- rig sampling;
- save/load round-trip;
- texture classes;
- the preparation script, including its refusal when splits share scenes;
- 7 degradations (parametrised);
- exactness of rectified-depth reprojection;
- the sign of the right-image shift used in reconstruction.

`tests/unit/test_neural_stereo.py`, 10 tests (skipped without PyTorch):
- padding and its inverse;
- disparity/depth conversion, including NaN at d ≤ doffs;
- augmentations keep disparity consistent;
- the sequence-loss formula against a hand computation;
- the small network's forward and backward pass;
- it learns a known shift, with a checkpoint round-trip;
- the trainer resumes from a checkpoint;
- RAFT-Stereo's sign on a known 6 px shift (CPU);
- RAFT-Stereo with mixed precision on the GPU (skipped without CUDA).

**Without the neural dependencies.** The dataset tests, the neural tests and the integration tests were run with `torch`, `lightglue`, `kornia` and `mlflow` made unimportable: the neural tests skip and all others pass. This is the CI configuration: CI does not install PyTorch.

## 19. Recommendations for Phase 7

1. **End-to-end learned MVS:** a cascade MVSNet variant using our SfM poses and depth ranges, compared with Phase 5 PatchMatch and with this phase's fused RAFT-Stereo depth on the same two scenes and metrics (`docs/theory/learned_mvs.md`, section 5). Check the licence first.
2. **Fix the fine-tuning failure:**
   - ablate repeated textures and periods in the training data;
   - add vertical-shift augmentation;
   - select checkpoints with a robust validation statistic;
   - use several seeds.
3. **Real data:** verify ETH3D's licence. Use the Middlebury full-resolution training set for fine-tuning with cross-validation, as the RAFT-Stereo authors did.
4. **Implement the missing Phase 5 per-pixel view selection,** then compare again.
5. **Calibration robustness:** yaw error is invisible to stereo. Estimate it with the SfM pipeline (self-calibration of the rig), rather than learning it.

## Errata (Phase 6.5 audit)

Found while tracing every number of this report to the saved results (`docs/phase6_5_report.md`, section 2). Only the summary table was wrong; the detailed tables and the conclusions were correct.

| Where | Previously | Saved result | Effect on conclusions |
|---|---|---|---|
| Summary, "Is our small network trained from scratch useful?" | bad-3 incl. missing 2.8 % | 5.8 % (test split, mean over 120 pairs; 5.5 % test_geometry, 5.7 % test_texture). 2.8 % was the value at degradation level "none" in the robustness study (12 pairs). The detailed table in section 3 already gave 5.8 %. | None: it still beats every classical method (23.5 % or more). |
| Summary, "Does fine-tuning on our synthetic data help?" | the median per-pair error "halves on all three test splits" | −46 % test, −38 % test_geometry, −10 % test_texture (full fine-tuning) | The improvement is large on test and test_geometry, small on test_texture. |

