"""Catalogue of the methods and metrics shown by the Reconstruction Lab.

Only descriptive facts live here (names, families, number of views, what was trained in this project
and where the implementation comes from). Every *measured* number is read from saved results by
:mod:`mv3d.app.results.tables`; nothing numerical is hard-coded, except the parameter counts, which are
cross-checked against the saved timing study by the tests.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodInfo:
    key: str
    label: str
    family: str  # "classical" | "learned"
    views: str  # e.g. "two-view (1 source)" or "multi-view (4 sources)"
    implementation: str  # who wrote the code
    training: str  # what was trained in this project ("—" for classical methods)
    phase: str
    color: str  # fixed colour per method, shared by every plot


# Colours: one hue per method family, kept identical in every tab and exported figure.
METHODS: dict[str, MethodInfo] = {m.key: m for m in [
    MethodInfo("bm_zncc", "ZNCC block matching", "classical", "two-view (1 source)", "ours (Phase 4)", "—",
               "4", "#9e9e9e"),
    MethodInfo("sgm_zncc", "SGM (ZNCC cost)", "classical", "two-view (1 source)", "ours (Phase 4)", "—", "4",
               "#bcaaa4"),
    MethodInfo("sgm_census", "SGM (census cost)", "classical", "two-view (1 source)", "ours (Phase 4)", "—", "4",
               "#8d6e63"),
    MethodInfo("opencv_sgbm", "OpenCV SGBM", "classical", "two-view (1 source)", "OpenCV library", "—", "4",
               "#ff9800"),
    MethodInfo("plane_sweep", "Plane-sweep MVS", "classical", "multi-view (2 of 4 sources per pixel)",
               "ours (Phase 4)", "—", "4", "#7e57c2"),
    MethodInfo("patchmatch", "PatchMatch MVS", "classical", "multi-view (4 sources); 1 source in the stereo benchmark",
               "ours (Phase 5)", "—", "5", "#5e35b1"),
    MethodInfo("raft_sceneflow", "RAFT-Stereo (pretrained)", "learned", "two-view (1 source)",
               "authors' code (MIT) + our adapter", "none: authors' SceneFlow weights", "6", "#42a5f5"),
    MethodInfo("raft_middlebury", "RAFT-Stereo (authors' Middlebury FT)", "learned", "two-view (1 source)",
               "authors' code (MIT) + our adapter", "none: authors' Middlebury weights", "6", "#90caf9"),
    MethodInfo("raft_ft_frozen_encoder", "RAFT-Stereo FT, frozen encoder", "learned", "two-view (1 source)",
               "authors' code (MIT) + our training loop", "fine-tuned here (10.0 M of 11.1 M parameters)", "6",
               "#7cb342"),
    MethodInfo("raft_ft_full", "RAFT-Stereo FT, full", "learned", "two-view (1 source)",
               "authors' code (MIT) + our training loop", "fine-tuned here (all 11.1 M parameters)", "6",
               "#00897b"),
    MethodInfo("tiny_scratch", "TinyStereo (ours, from scratch)", "learned", "two-view (1 source)",
               "ours (Phase 6)", "trained from scratch here (495 k parameters)", "6", "#e53935"),
    MethodInfo("sift", "SIFT + ratio test", "classical", "pairwise", "OpenCV detector, our matching", "—", "3",
               "#8d6e63"),
    MethodInfo("orb", "ORB + ratio test", "classical", "pairwise", "OpenCV detector, our matching", "—", "3",
               "#bcaaa4"),
    MethodInfo("sift_lightglue", "SIFT + LightGlue", "learned", "pairwise",
               "LightGlue (Apache-2.0), pretrained only", "none: authors' weights", "6", "#42a5f5"),
    MethodInfo("sift_lightglue_corrected", "SIFT (-0.25 px) + LightGlue", "learned", "pairwise",
               "LightGlue (Apache-2.0), pretrained only", "none: authors' weights", "6", "#90caf9"),
    MethodInfo("superpoint_lightglue", "SuperPoint + LightGlue", "learned", "pairwise",
               "SuperPoint (Magic Leap, non-commercial) + LightGlue, pretrained only", "none: authors' weights", "6",
               "#00897b"),
]}

# Parameter counts of the networks (from the Phase 6 timing study; checked by the tests).
PARAMETERS = {"raft_sceneflow": 11_116_176, "raft_middlebury": 11_116_176, "raft_ft_frozen_encoder": 11_116_176,
              "raft_ft_full": 11_116_176, "tiny_scratch": 495_424}

TRAINING_RUNS = ("raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch")

METRICS: dict[str, str] = {
    "coverage": "Fraction of evaluated pixels (valid ground truth) for which the method returns an estimate.",
    "epe": "End-point error: mean |d - d_gt| in pixels over pixels that have an estimate. 'mean' = mean over "
           "pairs of the per-pair EPE; 'median per pair' = median over pairs.",
    "median_err": "Median over pixels of |d - d_gt| (px), averaged over pairs.",
    "bad1": "Fraction of estimated pixels with |d - d_gt| > 1 px.",
    "bad2": "Fraction of estimated pixels with |d - d_gt| > 2 px.",
    "bad3": "Fraction of estimated pixels with |d - d_gt| > 3 px.",
    "bad3_incl_missing": "Like bad-3, but pixels without an estimate count as errors, so a method cannot look "
                         "accurate by rejecting difficult pixels. Use this to compare classical (sparse) and "
                         "learned (dense) methods.",
    "depth_absrel": "Mean |Z - Z_gt| / Z_gt over estimated pixels (depth from Z = f B / d).",
    "depth_mae_m": "Mean |Z - Z_gt| in metres over estimated pixels.",
    "precision": "Fraction of reconstructed points within tau of the true surface (accuracy).",
    "recall": "Fraction of observed ground-truth surface samples within tau of the reconstruction (completeness).",
    "fscore": "Harmonic mean of precision and recall at threshold tau.",
    "chamfer_m": "Mean point-to-surface distance of the cloud + mean sample-to-cloud distance (m).",
    "latency": "Wall-clock time per stereo pair including pre-processing (median over repeats). CPU and GPU "
               "timings are different hardware and are never comparable as equivalent.",
}


SHORT = {"bm_zncc": "ZNCC BM", "sgm_zncc": "SGM-ZNCC", "sgm_census": "SGM-census", "opencv_sgbm": "SGBM",
         "plane_sweep": "plane sweep", "patchmatch": "PatchMatch", "raft_sceneflow": "RAFT", "raft_middlebury": "RAFT-MB",
         "raft_ft_frozen_encoder": "RAFT-FT-frozen", "raft_ft_full": "RAFT-FT", "tiny_scratch": "TinyStereo",
         "sift": "SIFT", "orb": "ORB", "sift_lightglue": "SIFT+LG", "sift_lightglue_corrected": "SIFT-c+LG",
         "superpoint_lightglue": "SP+LG"}


def short_label(key: str) -> str:
    return SHORT.get(key, key)


def method_label(key: str) -> str:
    m = METHODS.get(key)
    return m.label if m else key


def method_color(key: str) -> str:
    m = METHODS.get(key)
    return m.color if m else "#607d8b"
