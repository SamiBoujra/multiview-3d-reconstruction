"""Plane-sweep multi-view stereo for one reference view (Collins 1996; Gallup et al. CVPR 2007).

A *plane family* is a normal ``n`` (reference camera frame) and a set of offsets ``delta``:
planes ``n^T X_ref = delta``. The fronto-parallel family (``n = (0, 0, 1)``, offsets =
depths uniform in inverse depth) is the classic sweep. Families aligned with dominant
scene planes (e.g. the ground, estimated from sparse SfM points with
:func:`mv3d.mvs.planes.dominant_planes`) follow slanted surfaces exactly; this is
Gallup et al.'s multi-direction sweep.

For every plane, each source image is warped into the reference view by

    H = K_s (R_rel + t_rel n^T / delta) K_ref^-1,     X_s = R_rel X_ref + t_rel,

and compared with the reference by ZNCC over a ``w x w`` window (cost ``1 - ZNCC``).
A window that leaves the source image is "unseen" (validity from a nearest-neighbour
warp of a ones image, eroded by the window; NaN borders cannot be used because
OpenCV's box filter propagates a NaN through its running sums). Per-source costs are combined by their mean or by the mean of the
``k`` best seen sources ("best_k", robust to occlusion; Kang et al. CVPR 2001).

Within a family, the volume ``(H, W, P)`` may be regularised by semi-global
aggregation (:func:`mv3d.stereo.matching.sgm`). Families are compared by the raw cost
of their best plane. With ``fill_textureless`` (SGM only), textureless pixels instead
keep the label propagated by the aggregation, and families are compared by aggregated
cost, since the raw costs of a textureless pixel all tie at 1. Measured on the
rendered scenes, this doubles the density but most filled depths are wrong
(docs/phase4_report.md), so it is off by default. The best plane is refined by a
parabola: in inverse depth for the fronto family, in ``delta`` otherwise.
Depth along the pixel ray ``x = K^-1 (u, v, 1)`` is ``Z = delta / (n^T x)``.

Pixels are invalid (NaN) when:
* the reference window is textureless (std < ``min_std``);
* the score (aggregated ZNCC) < ``min_zncc``;
* the best plane is at the end of its sweep;
* fewer than ``min_sources`` sources see the window at that plane.

Planes are processed by a thread pool; OpenCV and NumPy release the GIL.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from mv3d.camera.pinhole import PinholeCamera
from mv3d.stereo.matching import sgm

AGGREGATIONS = ("mean", "best_k")
FRONTO = np.array([0.0, 0.0, 1.0])


@dataclass
class PlaneFamily:
    normal: np.ndarray  # (3,) unit normal in the reference camera frame
    values: np.ndarray  # (P,) sweep parameters: inverse depths if ``inverse`` else offsets delta
    inverse: bool = False
    name: str = ""

    @property
    def deltas(self) -> np.ndarray:
        return 1.0 / self.values if self.inverse else self.values


@dataclass
class DepthMap:
    depth: np.ndarray  # (H, W) Z in the reference camera; NaN = no estimate
    score: np.ndarray  # (H, W) aggregated ZNCC of the chosen plane
    family: np.ndarray  # (H, W) index of the chosen family (-1 = none)
    timings_s: dict = field(default_factory=dict)


def fronto_family(z_near: float, z_far: float, num: int) -> PlaneFamily:
    if not (0 < z_near < z_far):
        raise ValueError("need 0 < z_near < z_far")
    return PlaneFamily(FRONTO.copy(), np.linspace(1.0 / z_near, 1.0 / z_far, int(num)), True, "fronto")


def world_plane_family(ref: PinholeCamera, normal_w: np.ndarray, h_min: float, h_max: float, num: int,
                       name: str = "", min_clearance: float = 0.02) -> PlaneFamily:
    """Planes ``n_w^T X_w = h`` for ``num`` heights spaced linearly in ``[h_min, h_max]``,
    expressed in ``ref``'s frame.

    With ``X_w = R^T (X_c - t)``, the plane is ``(R n_w)^T X_c = delta``, ``delta = h - n_w^T c``
    (``c`` the camera centre). Planes within ``min_clearance`` of the camera are dropped
    (degenerate homography).

    Linear spacing in height is used on purpose. Spacing uniform in ``1/delta``, the analogue
    of inverse depth, puts most planes just below a low camera. For a camera 0.5 m
    above the ground, it left 0.18 m between planes at the ground, and the ground
    error rose from 2.6 mm to 23 mm (docs/phase4_report.md).
    """
    n_w = np.asarray(normal_w, float) / np.linalg.norm(normal_w)
    n_c = ref.R_cw @ n_w
    deltas = np.linspace(float(h_min), float(h_max), int(num)) - float(n_w @ ref.center)
    return PlaneFamily(n_c, deltas[np.abs(deltas) > min_clearance], False, name)


def max_pixel_step(ref: PinholeCamera, src: PinholeCamera, family: PlaneFamily, grid: int = 9) -> float:
    """Largest image motion in ``src`` between neighbouring planes over a grid of reference
    pixels (a guide for choosing the number of planes)."""
    K = ref.intrinsics
    uu, vv = np.meshgrid(np.linspace(0, K.width - 1, grid), np.linspace(0, K.height - 1, grid))
    uv = np.column_stack([uu.ravel(), vv.ravel()])
    x = np.column_stack([uv, np.ones(len(uv))]) @ K.K_inv.T
    nx = x @ family.normal
    best = 0.0
    prev = None
    for dlt in family.deltas:
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = dlt / nx
        ok = Z > 0
        Xc = x * np.where(ok, Z, np.nan)[:, None]
        Xw = (Xc - ref.t_cw) @ ref.R_cw
        p = src.project(Xw).uv
        if prev is not None:
            step = np.linalg.norm(p - prev, axis=1)
            if np.isfinite(step).any():
                best = max(best, float(np.nanmax(step)))
        prev = p
    return best


def _box(img: np.ndarray, w: int) -> np.ndarray:
    return cv2.boxFilter(img, cv2.CV_32F, (w, w), normalize=True, borderType=cv2.BORDER_REFLECT)


def _relative(ref: PinholeCamera, src: PinholeCamera):
    R = src.R_cw @ ref.R_cw.T
    return R, src.t_cw - R @ ref.t_cw


def _parabola(vol: np.ndarray, kbest: np.ndarray) -> np.ndarray:
    P = vol.shape[0]
    kc = np.clip(kbest, 1, P - 2)
    cm = np.take_along_axis(vol, (kc - 1)[None], 0)[0]
    c0 = np.take_along_axis(vol, kc[None], 0)[0]
    cp = np.take_along_axis(vol, (kc + 1)[None], 0)[0]
    den = cm - 2 * c0 + cp
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den > 0, (cm - cp) / (2 * den), 0.0)
    off = np.clip(off, -0.5, 0.5)
    off[(kbest == 0) | (kbest == P - 1)] = 0.0
    return off


def plane_sweep(ref: PinholeCamera, ref_img: np.ndarray, srcs: list[PinholeCamera], src_imgs: list[np.ndarray],
                families: list[PlaneFamily], window: int = 7, aggregation: str = "best_k", k: int = 2,
                regularize: bool = False, P1: float = 0.03, P2: float = 0.3, sgm_paths: int = 8,
                min_std: float = 4.0, min_sources: int = 1, min_zncc: float = 0.5,
                fill_textureless: bool = False, threads: int | None = None) -> DepthMap:
    """Depth map of ``ref`` (see module docstring)."""
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be odd and >= 3")
    if not srcs or len(srcs) != len(src_imgs):
        raise ValueError("need at least one source camera with an image each")
    if not families:
        raise ValueError("need at least one plane family")
    if fill_textureless and not regularize:
        raise ValueError("fill_textureless needs regularize=True (labels come from the aggregation)")
    t0 = time.perf_counter()
    Kr = ref.intrinsics
    W, H = Kr.width, Kr.height
    I = np.asarray(ref_img, np.float32)
    mI = _box(I, window)
    vI = np.maximum(_box(I * I, window) - mI * mI, 0)
    S = len(srcs)
    kk = S if aggregation == "mean" else max(1, min(int(k), S))
    rel = [_relative(ref, s) for s in srcs]
    imgs = [np.asarray(x, np.float32) for x in src_imgs]
    one = np.ones((max(x.shape[0] for x in imgs), max(x.shape[1] for x in imgs)), np.uint8)
    kernel = np.ones((window + 2, window + 2), np.uint8)
    min_var = np.float32(min_std * min_std)
    nthreads = threads or max(1, (os.cpu_count() or 2) // 2)
    x_rays = np.stack(np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)), -1)
    x_rays = np.concatenate([x_rays, np.ones((H, W, 1))], -1) @ Kr.K_inv.T

    def plane_cost(n, delta, out_cost, out_seen, p):
        # k smallest seen costs per pixel by insertion (S and k are small)
        best = [np.full((H, W), np.inf, np.float32) for _ in range(kk)]
        seen = np.zeros((H, W), np.uint8)
        for (R, t), src, img in zip(rel, srcs, imgs):
            Hk = src.intrinsics.K @ (R + np.outer(t, n) / delta) @ Kr.K_inv
            w = cv2.warpPerspective(img, Hk, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            inside = cv2.warpPerspective(one, Hk, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ok = cv2.erode(inside, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            mW = _box(w, window)
            vW = _box(w * w, window) - mW * mW
            cov = _box(I * w, window) - mI * mW
            with np.errstate(divide="ignore", invalid="ignore"):
                c = 1.0 - cov / np.sqrt(vI * np.maximum(vW, 0))
            np.clip(c, 0.0, 2.0, out=c)
            c[vW < min_var] = 1.0
            c[~ok] = np.inf  # window (plus 1 px for bilinear support) not inside the source
            seen += ok
            for j in range(kk):  # insert c into the sorted list best[0] <= best[1] <= ...
                lo = np.minimum(best[j], c)
                c = np.maximum(best[j], c)
                best[j] = lo
        cnt = np.minimum(seen, kk).astype(np.float32)
        tot = np.zeros((H, W), np.float32)
        for b in best:
            tot += np.where(np.isfinite(b), b, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out_cost[p] = np.where(cnt > 0, tot / np.maximum(cnt, 1), 2.0)
        out_seen[p] = seen

    timings = {"cost": 0.0, "sgm": 0.0}
    best_raw = np.full((H, W), np.inf, np.float32)
    best_sel = np.full((H, W), np.inf, np.float32)  # family selection cost (aggregated with SGM)
    depth = np.full((H, W), np.nan, np.float32)
    fam_idx = np.full((H, W), -1, np.int16)
    seen_best = np.zeros((H, W), np.uint8)
    at_end = np.zeros((H, W), bool)
    for fi, fam in enumerate(families):
        deltas = fam.deltas
        P = len(deltas)
        if P < 3:
            continue
        tc = time.perf_counter()
        raw = np.empty((P, H, W), np.float32)
        seen_v = np.empty((P, H, W), np.uint8)
        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(lambda p: plane_cost(fam.normal, deltas[p], raw, seen_v, p), range(P)))
        timings["cost"] += time.perf_counter() - tc
        ts = time.perf_counter()
        if regularize:
            agg = np.moveaxis(sgm(np.moveaxis(raw, 0, -1), P1, P2, sgm_paths), -1, 0)
        else:
            agg = raw
        timings["sgm"] += time.perf_counter() - ts
        kb = np.argmin(agg, axis=0)
        c_raw = np.take_along_axis(raw, kb[None], 0)[0]
        off = _parabola(agg, kb)
        val = np.interp(kb + off, np.arange(P), fam.values)
        dl = 1.0 / val if fam.inverse else val
        nx = x_rays @ fam.normal
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = (dl / nx).astype(np.float32)
        c_sel = np.take_along_axis(agg, kb[None], 0)[0] if fill_textureless else c_raw
        take = (c_sel < best_sel) & (Z > 0)
        best_sel[take] = c_sel[take]
        best_raw[take] = c_raw[take]
        depth[take] = Z[take]
        fam_idx[take] = fi
        seen_best[take] = np.take_along_axis(seen_v, kb[None], 0)[0][take]
        at_end[take] = ((kb == 0) | (kb == P - 1))[take]
    score = 1.0 - best_raw
    textureless = vI < min_var
    weak = textureless | ~(score >= min_zncc)
    if fill_textureless:  # keep the SGM label where the window has no texture to judge it by
        weak = ~textureless & ~(score >= min_zncc)
    invalid = weak | at_end | (seen_best < min_sources) | ~np.isfinite(depth)
    depth[invalid] = np.nan
    timings["total"] = time.perf_counter() - t0
    return DepthMap(depth, score.astype(np.float32), fam_idx, timings)
