"""Feature offset, descriptor matching, verification and track building."""

import cv2
import numpy as np

from mv3d.camera.pinhole import Intrinsics
from mv3d.features.detection import SIFT_OFFSET_PX, Features, detect
from mv3d.matching.pairwise import VerifiedPair, build_tracks, match_descriptors


def _blobs(sigma=3.0, seed=0):
    H, W = 240, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 60.0)
    cen = []
    for cy in range(30, H - 30, 30):
        for cx in range(30, W - 30, 30):
            c = (cx + rng.uniform(-0.5, 0.5), cy + rng.uniform(-0.5, 0.5))
            cen.append(c)
            img += 150 * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * sigma**2))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), np.array(cen)


def _offset(feat, cen):
    d = np.linalg.norm(feat.uv[:, None] - cen[None], axis=2)
    near = d.min(1) < 1.0
    return (feat.uv[near] - cen[d.argmin(1)[near]]).mean(0)


def test_sift_offset_is_measured_and_corrected():
    img, cen = _blobs()
    raw = _offset(detect(img, "sift", correct_offset=False), cen)
    fixed = _offset(detect(img, "sift", correct_offset=True), cen)
    assert np.allclose(raw, SIFT_OFFSET_PX, atol=0.03)  # OpenCV 5.1 behaviour this project relies on
    assert np.abs(fixed).max() < 0.03


def test_matching_identical_images_is_identity():
    img = (np.random.default_rng(0).random((240, 320)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    f = detect(img, "sift")
    m = match_descriptors(f, f, ratio=0.8, mutual=True)
    assert len(m) > 50 and np.array_equal(m[:, 0], m[:, 1])


def _feat(uv):
    n = len(uv)
    return Features(np.asarray(uv, float), np.ones(n), np.zeros(n), np.ones(n), np.zeros(n, int),
                    np.zeros((n, 128), np.float32), "sift")


def test_tracks_union_find_and_inconsistent_components():
    F = [_feat([[0, 0], [1, 1], [2, 2]]) for _ in range(3)]
    R = np.eye(3)
    # chain 0-1-2 on keypoint 0; conflicting component: image 0 kp1 and kp2 both linked to image 1 kp1
    p01 = VerifiedPair(0, 1, np.array([[0, 0], [1, 1], [2, 1]]), np.ones(3, bool), R, np.ones(3))
    p12 = VerifiedPair(1, 2, np.array([[0, 0]]), np.ones(1, bool), R, np.ones(3))
    tr = build_tracks(F, [p01, p12])
    assert tr.mask.shape == (1, 3) and tr.mask.all() and tr.num_inconsistent == 1
    assert np.array_equal(tr.keypoint[0], [0, 0, 0])
