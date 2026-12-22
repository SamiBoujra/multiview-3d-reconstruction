"""mv3d: multi-view 3D reconstruction research code.

Phase 0 provides: configuration handling, a deterministic synthetic dataset
generator, dataset I/O, visualisation, and timing/system-info utilities.
Phase 1 adds the camera model (mv3d.camera) and multi-view geometry (mv3d.geometry).
Phase 2 adds bundle adjustment (mv3d.optimization) and incremental SfM (mv3d.sfm).
Phase 3 adds rendered images (mv3d.datasets.rendered), features, matching and the
image-to-reconstruction pipeline (mv3d.sfm.pipeline).
Phase 4 adds dense two-view stereo (mv3d.stereo) and multi-view stereo (mv3d.mvs).
Phase 5 adds PatchMatch multi-view stereo with per-pixel slanted planes (mv3d.mvs.patchmatch).
Phase 6 adds optional learned components (mv3d.neural: LightGlue/SuperPoint wrappers,
RAFT-Stereo adapter, a small stereo network, training) and a synthetic stereo dataset.
See ``mv3d.ROADMAP`` for which subpackages are implemented.
"""

__version__ = "0.0.1"

# Status of each subpackage. Anything marked as a future phase is an empty
# namespace on purpose: no placeholder implementations are provided.
ROADMAP = {
    "core": "Phase 0 - configuration, seeding, conventions",
    "datasets": "Phase 0 - synthetic generator, schema, I/O; Phase 3 exact textured-plane renderer; Phase 6 synthetic stereo pairs and degradations",
    "evaluation": "Phase 0 timing/system info; Phase 1 error metrics; Phase 2 Sim(3) alignment, SfM metrics; Phase 3 correspondence ground truth; Phase 4 dense metrics; Phase 5 normal metrics",
    "visualization": "Phase 0 - camera/point/observation plots",
    "camera": "Phase 1 - pinhole + Brown-Conrady camera model with analytic Jacobians",
    "geometry": "Phase 1 - rotations, transforms, triangulation, epipolar geometry, PnP, RANSAC; Phase 2 robust triangulation",
    "features": "Phase 3 - SIFT/ORB detection (OpenCV) with SIFT +0.25 px offset correction",
    "matching": "Phase 3 - ratio/mutual matching, essential-matrix verification, union-find tracks",
    "sfm": "Phase 2 - incremental SfM (known intrinsics); Phase 3 images-to-reconstruction pipeline",
    "optimization": "Phase 2 - Schur LM bundle adjustment (block-sparse assembly since Phase 3), robust losses, observability",
    "stereo": "Phase 4 - rectification, cost volumes, semi-global matching; Phase 6 rectified-depth reprojection",
    "mvs": "Phase 4 - plane-sweep depth maps (scene-aligned plane families), fusion; Phase 5 - PatchMatch",
    "neural": "Phase 6 - optional (PyTorch): learned features/matching wrappers, RAFT-Stereo adapter, small stereo net, training",
    "app": "Phase 6.5 - desktop application (PySide6, optional): demo mode on a cached result bundle, live mode on the code above",
    "selection": "future phase - adaptive camera-view selection",
}
