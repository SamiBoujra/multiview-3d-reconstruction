# experiments

One script per phase. Each run records its config, seeds and system info in `summary.json`.

- `phase1_geometry.py`: camera model and two-/multi-view geometry (`configs/phase1.yaml`).
- `phase2_sfm.py`: bundle adjustment and incremental SfM (`configs/phase2.yaml`).
- `phase3_images.py`: rendered images, feature matching and the image-to-reconstruction pipeline (`configs/phase3.yaml`).
- `phase4_dense.py`: rectification, two-view stereo, plane-sweep MVS and fusion on rendered scenes (`configs/phase4.yaml`).
- `phase5_patchmatch.py`: PatchMatch MVS against the Phase 4 plane sweep, fusion, texture study (`configs/phase5.yaml`).
- `phase6_matching.py`: SuperPoint/SIFT + LightGlue against SIFT/ORB + ratio test, matching metrics and SfM (`configs/phase6.yaml`).
- `phase6_stereo.py`: classical vs learned stereo (RAFT-Stereo pretrained and fine-tuned, a small network from scratch) on the synthetic stereo dataset and Middlebury; robustness and timing studies. Entry point alias: `scripts/evaluate_stereo.py`.
- `phase6_reconstruction.py`: dense multi-view reconstruction assembled from learned two-view depth maps (not end-to-end learned MVS), fused with the Phase 4 engine. Entry point alias: `scripts/reconstruct_neural.py`.

Phase 6 needs the optional neural dependencies (`requirements/neural-py311.txt`, `scripts/fetch_neural_assets.py`); the Phase 0-5 experiments do not.
