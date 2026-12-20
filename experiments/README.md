# experiments

One script per phase. Each run records its config, seeds and system info in `summary.json`.

- `phase1_geometry.py`: camera model and two-/multi-view geometry (`configs/phase1.yaml`).
- `phase2_sfm.py`: bundle adjustment and incremental SfM (`configs/phase2.yaml`).
- `phase3_images.py`: rendered images, feature matching and the image-to-reconstruction pipeline (`configs/phase3.yaml`).
- `phase4_dense.py`: rectification, two-view stereo, plane-sweep MVS and fusion on rendered scenes (`configs/phase4.yaml`).
- `phase5_patchmatch.py`: PatchMatch MVS against the Phase 4 plane sweep, fusion, texture study (`configs/phase5.yaml`).
