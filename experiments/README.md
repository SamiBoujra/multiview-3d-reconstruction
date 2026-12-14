# experiments

One script per phase. Each run records its config, seeds and system info in `summary.json`.

- `phase1_geometry.py`: camera model and two-/multi-view geometry (`configs/phase1.yaml`).
- `phase2_sfm.py`: bundle adjustment and incremental SfM (`configs/phase2.yaml`).
