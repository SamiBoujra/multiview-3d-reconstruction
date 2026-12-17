"""Rectification and dense two-view matching (mv3d.stereo)."""

import cv2
import numpy as np
import pytest

from mv3d.camera.pinhole import PinholeCamera
from mv3d.core.config import load_config
from mv3d.datasets.synthetic import build_cameras
from mv3d.stereo import matching as M
from mv3d.stereo.rectify import rectify_pair
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def ring_cams():
    cfg = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    return [PinholeCamera.from_dataset_camera(c) for c in build_cameras(cfg["dataset"])]


@pytest.mark.parametrize("a,b", [(0, 1), (1, 0), (0, 2), (0, 16)])
def test_rectification_aligns_rows_and_gives_disparity_formula(ring_cams, a, b):
    pr = rectify_pair(ring_cams[a], ring_cams[b])
    rng = np.random.default_rng(1)
    X = rng.uniform([-1.5, -1.5, -0.6], [1.5, 1.5, 0.6], (500, 3))
    pl, pq = pr.left.project(X).uv, pr.right.project(X).uv
    assert np.abs(pl[:, 1] - pq[:, 1]).max() < 1e-9
    z = pr.left.world_to_camera(X)[:, 2]
    assert np.abs((pl[:, 0] - pq[:, 0]) - pr.depth_to_disparity(z)).max() < 1e-9
    assert np.allclose(pr.disparity_to_depth(pr.depth_to_disparity(z)), z)
    assert pr.swapped == (a > b and b != 16 and a - b == 1)  # (1, 0): camera 0 is on the right of camera 1
    # same geometry whatever the input order
    other = rectify_pair(ring_cams[b], ring_cams[a])
    assert np.allclose(other.left.R_cw, pr.left.R_cw) and np.isclose(other.baseline, pr.baseline)


def test_census_transform_bits():
    img = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.float32)
    c = M.census_transform(img, 3, 3)
    # centre 5: neighbours in raster order 1 2 3 4 | 6 7 8 9 -> bits set where neighbour < centre
    assert int(c[1, 1]) == 0b00001111


def _naive_sgm(C, P1, P2, paths):
    H, W, D = C.shape
    S = np.zeros_like(C, dtype=np.float64)
    for dx, dy in paths:
        L = np.zeros_like(C, dtype=np.float64)
        us = range(W) if dx >= 0 else range(W - 1, -1, -1)
        vs = range(H) if dy >= 0 else range(H - 1, -1, -1)
        order = [(v, u) for v in vs for u in us] if dx == 0 else [(v, u) for u in us for v in vs]
        for v, u in order:
            pv, pu = v - dy, u - dx
            if not (0 <= pv < H and 0 <= pu < W):
                L[v, u] = C[v, u]
                continue
            prev = L[pv, pu]
            m = prev.min()
            for d in range(D):
                cand = [prev[d], m + P2]
                if d > 0:
                    cand.append(prev[d - 1] + P1)
                if d < D - 1:
                    cand.append(prev[d + 1] + P1)
                L[v, u, d] = C[v, u, d] + min(cand) - m
        S += L
    return S


@pytest.mark.parametrize("paths", [4, 8])
def test_sgm_matches_direct_recursion(paths):
    rng = np.random.default_rng(0)
    C = rng.uniform(0, 10, (5, 6, 4)).astype(np.float32)
    got = M.sgm(C, 1.5, 6.0, paths)
    want = _naive_sgm(C, 1.5, 6.0, M.PATHS_4 if paths == 4 else M.PATHS_8)
    assert np.allclose(got, want, atol=1e-3)


def _texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 255, (h, w)).astype(np.float32)
    return cv2.GaussianBlur(t, (0, 0), 1.2) * 1.5


def test_block_matching_integer_and_subpixel_shift():
    L = _texture(60, 160)
    for shift in (7.0, 7.3):
        Mx = np.float32([[1, 0, shift], [0, 1, 0]])  # right(u) = left(u + shift): disparity = shift
        R = cv2.warpAffine(L, Mx, (160, 60), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REFLECT)
        vol = M.cost_volume(L, R, 0, 16, "zncc", window=9)
        d = M.select_disparity(vol, 0, lr_check_px=1.0, invalid_cost=2.0)
        inner = d[10:-10, 25:-10]
        assert np.nanmedian(np.abs(inner - shift)) < 0.05  # parabola refinement
        if shift == 7.0:
            di = M.select_disparity(vol, 0, lr_check_px=1.0, invalid_cost=2.0, subpixel=False)
            assert np.nanmedian(di[10:-10, 25:-10]) == 7.0
        assert np.isnan(d[:, :3]).all()  # no right pixel for u < d: rejected


def test_census_sgm_and_opencv_on_integer_shift():
    L = _texture(60, 160, 1)
    R = np.roll(L, -5, axis=1)  # right(u) = left(u + 5)
    vol = M.sgm(M.cost_volume(L, R, 0, 16, "census"), 8.0, 96.0, 8)
    d = M.select_disparity(vol, 0, lr_check_px=1.0, subpixel=False)
    assert np.nanmedian(d[10:-10, 20:-20]) == 5
    dc = M.opencv_sgbm(L, R, 0, 16, block=5)
    assert abs(np.nanmedian(dc[10:-10, 30:-20]) - 5) < 0.1


def test_cost_volume_rejects_bad_arguments():
    L = _texture(20, 30)
    with pytest.raises(ValueError):
        M.cost_volume(L, L, 0, 4, "sad")
    with pytest.raises(ValueError):
        M.cost_volume(L, L, 0, 4, "zncc", window=4)
    with pytest.raises(ValueError):
        M.sgm(np.zeros((2, 2, 2), np.float32), 1, 2, paths=6)
