"""mv3d: multi-view 3D reconstruction research code.

Phase 0 provides: configuration handling, a deterministic synthetic dataset
generator, dataset I/O, visualisation, and timing/system-info utilities.
See ``mv3d.ROADMAP`` for which subpackages are implemented.
"""

__version__ = "0.0.1"

# Status of each subpackage. Anything marked as a future phase is an empty
# namespace on purpose: no placeholder implementations are provided.
ROADMAP = {
    "core": "Phase 0 - configuration, seeding, conventions",
    "datasets": "Phase 0 - synthetic generator, schema, I/O",
    "evaluation": "Phase 0 - timing and system information (metrics: later phases)",
    "visualization": "Phase 0 - camera/point/observation plots",
    "camera": "Phase 1 - production pinhole/distortion camera models",
    "geometry": "Phase 1+ - transforms, triangulation, epipolar geometry",
    "features": "future phase - keypoint detection/description",
    "matching": "future phase - descriptor matching, outlier rejection",
    "sfm": "future phase - incremental/global structure from motion",
    "optimization": "future phase - bundle adjustment",
    "stereo": "future phase - two-view dense stereo",
    "mvs": "future phase - multi-view stereo",
    "neural": "future phase - learning-based components (optional GPU)",
    "selection": "future phase - adaptive camera-view selection",
}
