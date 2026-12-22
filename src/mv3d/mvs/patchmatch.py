"""PatchMatch multi-view stereo with per-pixel slanted planes (Bleyer et al. BMVC 2011;
Galliani et al. "Gipuma", ICCV 2015; Schoenberger et al. COLMAP, ECCV 2016).

Every reference pixel ``p`` carries a plane hypothesis ``n^T X = delta`` in the reference
camera frame (unit normal ``n`` facing the camera, ``n^T x_p < 0`` for the pixel ray
``x_p = K^-1 (u, v, 1)``). Its depth is ``Z = delta / (n^T x_p)``. The plane induces, for
each source view ``s`` with ``X_s = R X + t``, the homography

    H_p = K_s (R + t n^T / delta) K_ref^-1,

so the window around ``p`` is compared with its image under ``H_p`` rather than with a
fronto-parallel copy: slanted surfaces are matched without distortion.

Cost of a hypothesis: for each source, ``1 - ZNCC`` between the reference samples
``I(p + o)`` and bilinear source samples at ``H_p (p + o)``, over sparse window offsets
``o`` (``window`` x ``window`` with ``stride``, as in Gipuma), weighted by a spatial
Gaussian ``exp(-|o|^2 / 2 sigma_s^2)`` (``sigma_s`` = half the window radius by default), zero
outside the reference image. Optional bilateral weights additionally multiply by
``exp(-(I(p+o) - I(p))^2 / 2 sigma_c^2)`` (Yoon & Kweon 2006), down-weighting samples
that probably lie on another surface; this targets edge fattening. A source is unusable
for a pixel when any sample falls outside it or behind the camera, and is scored 1 when
its window has less than ``min_std`` contrast. Per-source costs are combined by the mean
of the ``k`` best usable sources (as the Phase 4 plane sweep). A pixel whose own
reference window has less than ``min_std`` contrast has no evidence for any plane: it is
not optimised and stays invalid.

Optimisation (Gipuma's red-black scheme, vectorised): pixels are split by the parity of
``u + v``; all pixels of one colour are updated at once from the other colour, so every
update is a parallel array operation. Per half-iteration, each pixel tests

* propagation: the planes of its 4 neighbours at distance 1 and 4 at distance ``far``
  (all of the other colour), and
* refinement: a random plane, and the current plane with its depth and/or normal
  perturbed; the perturbation scale halves every iteration.

A candidate replaces the current plane only if its cost is lower. Initial planes are
random: depth uniform in inverse depth over ``[z_min, z_max]``, normal uniform in a cone
of ``max_normal_deg`` around the reversed viewing ray.

Pixels whose final score (``1 - cost``) is below ``min_zncc`` are invalid (NaN).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from mv3d.camera.pinhole import PinholeCamera

_REMAP_W = 4096  # cv2.remap needs map dimensions below 32767


@dataclass
class PatchMatchResult:
    depth: np.ndarray  # (H, W) Z in the reference camera; NaN = invalid
    normal: np.ndarray  # (H, W, 3) unit normal in the reference camera frame
    score: np.ndarray  # (H, W) aggregated ZNCC (1 - cost)
    history: list = field(default_factory=list)  # per iteration: mean cost, accepted fraction, time
    timings_s: dict = field(default_factory=dict)


def _relative(ref: PinholeCamera, src: PinholeCamera):
    R = src.R_cw @ ref.R_cw.T
    return R, src.t_cw - R @ ref.t_cw


def _sample(img: np.ndarray, su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """Bilinear samples of ``img`` at float coordinates; NaN outside the image."""
    shape = su.shape
    n = su.size
    if n % _REMAP_W == 0:  # no copy: the chunk size is chosen so that this is the usual case
        out = cv2.remap(img, su.reshape(-1, _REMAP_W), sv.reshape(-1, _REMAP_W), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
        return out.reshape(shape)
    m = -(-n // _REMAP_W) * _REMAP_W
    mu = np.full(m, -10.0, np.float32)
    mv = np.full(m, -10.0, np.float32)
    mu[:n] = su.ravel()
    mv[:n] = sv.ravel()
    out = cv2.remap(img, mu.reshape(-1, _REMAP_W), mv.reshape(-1, _REMAP_W), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    return out.ravel()[:n].reshape(shape)


def random_normals(rays: np.ndarray, max_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Unit normals uniform in a cone of half-angle ``max_deg`` around ``-ray`` (per row)."""
    a = -rays / np.linalg.norm(rays, axis=1, keepdims=True)
    N = len(a)
    cos_max = np.cos(np.radians(max_deg))
    c = rng.uniform(cos_max, 1.0, N)
    s = np.sqrt(np.maximum(0.0, 1.0 - c * c))
    phi = rng.uniform(0, 2 * np.pi, N)
    helper = np.where(np.abs(a[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(a, e1)
    return c[:, None] * a + s[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)


class _Colour:
    """Reference-side data of one checkerboard colour (fixed for the whole run).

    Only *active* pixels are kept: those whose reference window has at least ``min_std``
    contrast. The cost of every hypothesis is 2 at the others (no evidence), so no
    candidate could ever replace their plane; skipping them changes nothing but time.
    """

    def __init__(self, idx, u, v, x, ref_s, w, min_var):
        wn = w / np.maximum(w.sum(0, keepdims=True), 1e-12)
        rc = ref_s - (wn * ref_s).sum(0)  # centred reference samples
        vr = (wn * rc * rc).sum(0)
        keep = vr >= min_var
        self.idx, self.u, self.v, self.x = idx[keep], u[keep], v[keep], x[keep]  # flat index, column, row, ray
        self.w = wn[:, keep].astype(np.float32)  # (O, N) normalised weights
        self.wrc = (wn * rc)[:, keep].astype(np.float32)  # weighted centred samples (for the covariance)
        self.vr = vr[keep].astype(np.float32)


def patchmatch(ref: PinholeCamera, ref_img: np.ndarray, srcs: list[PinholeCamera], src_imgs: list[np.ndarray],
               z_min: float, z_max: float, iterations: int = 6, window: int = 11, stride: int = 2, k: int = 2,
               bilateral: bool = False, sigma_color: float = 12.0, sigma_space: float | None = None,
               far: int = 5, max_normal_deg: float = 80.0, min_std: float = 2.0, min_zncc: float = 0.5,
               init: tuple[np.ndarray, np.ndarray] | None = None, seed: int = 0, threads: int | None = None,
               chunk_px: int = 4096,
               callback: Callable[[int, np.ndarray, np.ndarray, np.ndarray], None] | None = None) -> PatchMatchResult:
    """Depth and normal map of ``ref`` (see module docstring).

    ``init`` optionally gives starting (depth (H, W), normal (H, W, 3)), e.g. a plane-sweep
    result; NaN depths keep random hypotheses, and normals pointing away from the camera
    are flipped (same plane). ``callback(iteration, depth, normal, cost)`` is called
    after the initialisation (iteration 0) and after every iteration, with unfiltered maps.
    """
    if not (0 < z_min < z_max):
        raise ValueError("need 0 < z_min < z_max")
    if window < 3 or window % 2 == 0 or stride < 1:
        raise ValueError("window must be odd and >= 3, stride >= 1")
    if far < 1 or far % 2 == 0:
        raise ValueError("far must be odd (neighbours of the other checkerboard colour)")
    if not srcs or len(srcs) != len(src_imgs):
        raise ValueError("need at least one source camera with an image each")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Kr = ref.intrinsics
    W, H = Kr.width, Kr.height
    Kinv = Kr.K_inv
    I = np.asarray(ref_img, np.float32)
    r = window // 2
    offs = np.arange(-r, r + 1, stride)
    ou, ov = (a.ravel().astype(np.float32) for a in np.meshgrid(offs, offs))
    sig_s = float(sigma_space) if sigma_space else r / 2.0 + 1e-9
    Ipad = cv2.copyMakeBorder(I, r, r, r, r, cv2.BORDER_CONSTANT, value=0.0)
    inside_pad = cv2.copyMakeBorder(np.ones_like(I), r, r, r, r, cv2.BORDER_CONSTANT, value=0.0)
    rel = [_relative(ref, s) for s in srcs]
    mats = [(s.intrinsics.K @ R @ Kinv, s.intrinsics.K @ t) for (R, t), s in zip(rel, srcs)]
    imgs = [np.asarray(x, np.float32) for x in src_imgs]
    S = len(srcs)
    kk = max(1, min(int(k), S))
    min_var = np.float32(min_std * min_std)
    nthreads = threads or max(1, (os.cpu_count() or 2) // 2)
    vv, uu = np.mgrid[0:H, 0:W]
    rays_all = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3).astype(np.float64) @ Kinv.T

    colours = []
    for c in (0, 1):
        sel = ((uu + vv) % 2 == c).ravel()
        u, v = uu.ravel()[sel], vv.ravel()[sel]
        ref_s = np.stack([Ipad[v + r + int(b), u + r + int(a)] for a, b in zip(ou, ov)])  # (O, N)
        w = np.stack([inside_pad[v + r + int(b), u + r + int(a)] for a, b in zip(ou, ov)]).astype(np.float64)
        w = w * np.exp(-(ou ** 2 + ov ** 2)[:, None] / (2 * sig_s ** 2))
        if bilateral:
            w = w * np.exp(-((ref_s - I[v, u]) ** 2) / (2 * sigma_color ** 2))
        colours.append(_Colour(np.flatnonzero(sel), u, v, rays_all[sel], ref_s, w, min_var))

    mats32 = [(A.astype(np.float32), b.astype(np.float32)) for A, b in mats]

    def cost_chunk(col: _Colour, sl: slice, n: np.ndarray, delta: np.ndarray, out: np.ndarray):
        # H_p (p + o) is affine in the offset o: split every coordinate into a per-pixel
        # part (length m) and a per-offset part (length O) and add them by broadcasting.
        u = col.u[sl].astype(np.float32)
        v = col.v[sl].astype(np.float32)
        cv = ((n @ Kinv) / delta[:, None]).astype(np.float32)  # rows K^-T n / delta
        cq = (cv[:, 0] * u + cv[:, 1] * v + cv[:, 2])[None, :] + ou[:, None] * cv[:, 0] + ov[:, None] * cv[:, 1]
        wgt, wrc, vr = col.w[:, sl], col.wrc[:, sl], col.vr[sl]
        costs = np.empty((S, len(u)), np.float32)
        for si, ((A, b), img) in enumerate(zip(mats32, imgs)):
            X, Y, Z = (np.multiply(cq, b[i]) for i in range(3))
            for i, C in enumerate((X, Y, Z)):
                C += (A[i, 0] * u + A[i, 1] * v + A[i, 2])[None, :]
                C += (A[i, 0] * ou + A[i, 1] * ov)[:, None]
            behind = Z <= 1e-6
            with np.errstate(divide="ignore", invalid="ignore"):
                np.reciprocal(Z, out=Z)
                X *= Z
                Y *= Z
            np.putmask(X, behind, -10.0)
            smp = _sample(img, X, Y)
            ms = np.einsum("ij,ij->j", wgt, smp)
            vs = np.einsum("ij,ij->j", wgt * smp, smp) - ms * ms
            cov = np.einsum("ij,ij->j", wrc, smp)
            with np.errstate(divide="ignore", invalid="ignore"):
                cst = 1.0 - cov / np.sqrt(vr * np.maximum(vs, 0))
            cst = np.clip(cst, 0.0, 2.0)
            cst[vs < min_var] = 1.0
            cst[~np.isfinite(ms)] = np.inf  # a sample outside the source or behind it
            costs[si] = cst
        costs.sort(axis=0)
        best = costs[:kk]
        fin = np.isfinite(best)
        cnt = fin.sum(0)
        tot = np.where(fin, best, 0).sum(0)
        res = np.where(cnt > 0, tot / np.maximum(cnt, 1), 2.0).astype(np.float32)
        out[sl] = res

    chunk = int(chunk_px)

    def cost(col: _Colour, n: np.ndarray, delta: np.ndarray) -> np.ndarray:
        N = len(col.u)
        out = np.empty(N, np.float32)
        sls = [slice(a, min(a + chunk, N)) for a in range(0, N, chunk)]
        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(lambda s: cost_chunk(col, s, n[s], delta[s], out), sls))
        return out

    # ---------------------------------------------------------------- state: planes on the full grid
    normal = np.empty((H * W, 3))
    delta = np.empty(H * W)
    lo, hi = 1.0 / z_max, 1.0 / z_min

    def random_planes(idx):
        z = 1.0 / rng.uniform(lo, hi, len(idx))
        nr = random_normals(rays_all[idx], max_normal_deg, rng)
        return nr, z * np.einsum("ij,ij->i", nr, rays_all[idx])

    nr, dl = random_planes(np.arange(H * W))
    normal[:], delta[:] = nr, dl
    if init is not None:
        z0 = np.asarray(init[0], float).ravel()
        n0 = np.asarray(init[1], float).reshape(-1, 3)
        ok = np.isfinite(z0) & (z0 > 0) & np.all(np.isfinite(n0), axis=1)
        n0 = np.where(ok[:, None], n0, 0.0)
        facing = np.einsum("ij,ij->i", n0, rays_all)
        n0 = np.where((facing > 0)[:, None], -n0, n0)  # same plane, normal towards the camera
        ok &= facing != 0
        normal[ok] = n0[ok]
        delta[ok] = z0[ok] * np.einsum("ij,ij->i", n0[ok], rays_all[ok])
    cur = np.full(H * W, 2.0, np.float32)  # inactive pixels keep cost 2 (no texture: no evidence)
    for col in colours:
        cur[col.idx] = cost(col, normal[col.idx], delta[col.idx])

    def depth_of(idx, n, dl):
        with np.errstate(divide="ignore", invalid="ignore"):
            return dl / np.einsum("ij,ij->i", n, rays_all[idx])

    def emit(it):
        if callback is not None:
            callback(it, depth_of(np.arange(H * W), normal, delta).reshape(H, W), normal.reshape(H, W, 3),
                     cur.reshape(H, W))

    emit(0)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-far, 0), (far, 0), (0, -far), (0, far)]
    history = []
    z_scale = 0.5 * (z_max - z_min)
    n_scale = 0.5  # radians-ish perturbation of the normal (scaled vector noise)
    for it in range(1, int(iterations) + 1):
        ti = time.perf_counter()
        accepted = 0
        for col in colours:
            idx = col.idx
            N = len(idx)
            best_c = cur[idx].copy()
            best_n = normal[idx].copy()
            best_d = delta[idx].copy()
            cands = []
            for du, dv in nbrs:  # odd |du| + |dv|: always the other colour
                qu = np.clip(col.u + du, 0, W - 1)
                qv = np.clip(col.v + dv, 0, H - 1)
                q = qv * W + qu
                cands.append((normal[q], delta[q]))
            # refinement candidates around the current plane
            z_cur = depth_of(idx, best_n, best_d)
            n_rand, d_rand = random_planes(idx)
            n_pert = best_n + n_scale * rng.normal(size=(N, 3))
            n_pert /= np.linalg.norm(n_pert, axis=1, keepdims=True)
            facing = np.einsum("ij,ij->i", n_pert, col.x) < -0.05
            n_pert = np.where(facing[:, None], n_pert, best_n)
            z_pert = np.clip(z_cur + z_scale * rng.uniform(-1, 1, N), z_min, z_max)
            cands.append((n_rand, d_rand))
            cands.append((best_n, z_pert * np.einsum("ij,ij->i", best_n, col.x)))
            cands.append((n_pert, z_cur * np.einsum("ij,ij->i", n_pert, col.x)))
            cands.append((n_pert, z_pert * np.einsum("ij,ij->i", n_pert, col.x)))
            for n_c, d_c in cands:
                z_c = depth_of(idx, n_c, d_c)
                valid = np.isfinite(z_c) & (z_c >= z_min) & (z_c <= z_max) & \
                    (np.einsum("ij,ij->i", n_c, col.x) < 0)
                cc = cost(col, n_c, np.where(valid, d_c, best_d))
                better = valid & (cc < best_c)
                best_c[better] = cc[better]
                best_n[better] = n_c[better]
                best_d[better] = d_c[better]
            accepted += int((best_c < cur[idx]).sum())
            cur[idx] = best_c
            normal[idx] = best_n
            delta[idx] = best_d
        z_scale *= 0.5
        n_scale *= 0.5
        history.append({"iteration": it, "mean_cost": float(np.mean(cur)),
                        "accepted_fraction": accepted / (H * W), "time_s": time.perf_counter() - ti})
        emit(it)
    depth = depth_of(np.arange(H * W), normal, delta).astype(np.float32)
    score = (1.0 - cur).astype(np.float32)
    depth[~(score >= min_zncc) | ~np.isfinite(depth)] = np.nan
    return PatchMatchResult(depth.reshape(H, W), normal.reshape(H, W, 3).astype(np.float32), score.reshape(H, W),
                            history, {"total": time.perf_counter() - t0})
