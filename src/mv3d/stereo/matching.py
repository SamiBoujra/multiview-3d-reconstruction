"""Dense matching on rectified pairs: cost volumes, semi-global aggregation, disparity.

Cost volumes have shape ``(H, W, D)`` (float32, lower = better). Label ``k`` stands for
disparity ``d = d_min + k``: left pixel ``u`` is compared with right pixel ``u - d``.
Labels whose right pixel (or matching window) leaves the image get the cost
``invalid_cost``; :func:`select_disparity` marks pixels with no valid label as NaN.

Costs:

* ``zncc``: ``1 - ZNCC`` over a ``w x w`` window, in [0, 2]. Windows with an
  intensity standard deviation below ``min_std`` get the neutral cost 1.
* ``census``: Hamming distance between census bit strings (``h x w`` window, centre
  excluded; at most 63 bits), optionally summed over a window (block matching).

:func:`sgm` is semi-global matching (Hirschmüller, PAMI 2008): along 4 or 8 straight
paths,

    L_r(p, d) = C(p, d) + min(L_r(p-r, d), L_r(p-r, d+-1) + P1, min_k L_r(p-r, k) + P2)
                - min_k L_r(p-r, k),

and the path costs are summed. Every update is vectorised over a whole image column
or row.

:func:`select_disparity` takes the best label, refines it with a parabola through the
neighbouring costs, and applies a uniqueness test and a left-right check. The right
disparity map is read from the same (aggregated) volume, as OpenCV's SGBM does, rather
than from a second aggregation.
"""

from __future__ import annotations

import cv2
import numpy as np

COSTS = ("zncc", "census")


def _box(img: np.ndarray, w: int) -> np.ndarray:
    return cv2.boxFilter(img, cv2.CV_32F, (w, w), normalize=True, borderType=cv2.BORDER_REFLECT)


def _shift_right_image(img: np.ndarray, d: int, fill: float = 0.0) -> np.ndarray:
    """``out[:, u] = img[:, u - d]`` (fill outside)."""
    out = np.full_like(img, fill)
    W = img.shape[1]
    if d >= 0:
        if d < W:
            out[:, d:] = img[:, : W - d]
    else:
        if -d < W:
            out[:, : W + d] = img[:, -d:]
    return out


def _valid_columns(W: int, d: int, half: int) -> np.ndarray:
    """Columns ``u`` whose right window ``u - d +- half`` lies inside ``[0, W-1]``."""
    u = np.arange(W)
    return (u - d - half >= 0) & (u - d + half <= W - 1)


def census_transform(img: np.ndarray, h: int = 7, w: int = 9) -> np.ndarray:
    """Census bit strings (uint64) over an ``h x w`` window; border pixels replicate."""
    if h * w - 1 > 64:
        raise ValueError("census window larger than 64 bits")
    img = np.asarray(img, np.float32)
    ph, pw = h // 2, w // 2
    pad = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    H, W = img.shape
    out = np.zeros((H, W), np.uint64)
    bit = 0
    for dy in range(-ph, ph + 1):
        for dx in range(-pw, pw + 1):
            if dy == 0 and dx == 0:
                continue
            nb = pad[ph + dy: ph + dy + H, pw + dx: pw + dx + W]
            out |= (nb < img).astype(np.uint64) << np.uint64(bit)
            bit += 1
    return out


def cost_volume(left: np.ndarray, right: np.ndarray, d_min: int, num_disp: int, cost: str = "census",
                window: int = 1, census_size: tuple[int, int] = (7, 9), min_std: float = 2.0,
                invalid_cost: float | None = None) -> np.ndarray:
    """Matching cost for ``num_disp`` disparities from ``d_min`` (see module docstring).

    ``window`` is the ZNCC window, or for census the box over which Hamming distances are
    averaged (1 = pixel-wise, as used with SGM).
    """
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}")
    L = np.asarray(left, np.float32)
    R = np.asarray(right, np.float32)
    H, W = L.shape
    vol = np.empty((H, W, num_disp), np.float32)
    if cost == "zncc":
        if window < 3 or window % 2 == 0:
            raise ValueError("ZNCC window must be odd and >= 3")
        half = window // 2
        bad = 2.0 if invalid_cost is None else invalid_cost
        mL = _box(L, window)
        vL = np.maximum(_box(L * L, window) - mL * mL, 0)
        mR = _box(R, window)
        vR = np.maximum(_box(R * R, window) - mR * mR, 0)
        sL = np.sqrt(vL)
        for k in range(num_disp):
            d = d_min + k
            Rs = _shift_right_image(R, d)
            cov = _box(L * Rs, window) - mL * _shift_right_image(mR, d)
            sR = np.sqrt(_shift_right_image(vR, d))
            with np.errstate(divide="ignore", invalid="ignore"):
                z = cov / (sL * sR)
            c = 1.0 - np.clip(z, -1, 1)
            c[(sL < min_std) | (sR < min_std)] = 1.0
            c[:, ~_valid_columns(W, d, half)] = bad
            vol[..., k] = c
        return vol
    ch, cw = census_size
    nbits = ch * cw - 1
    bad = float(nbits) if invalid_cost is None else invalid_cost
    cL, cR = census_transform(L, ch, cw), census_transform(R, ch, cw)
    half = window // 2
    for k in range(num_disp):
        d = d_min + k
        ham = np.bitwise_count(cL ^ _shift_right_image(cR, d)).astype(np.float32)
        if window > 1:
            ham = _box(ham, window)
        ham[:, ~_valid_columns(W, d, max(half, cw // 2))] = bad
        vol[..., k] = ham
    return vol


# ----------------------------------------------------------------------------- SGM
PATHS_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
PATHS_8 = PATHS_4 + ((1, 1), (-1, -1), (1, -1), (-1, 1))


def _step(C_t: np.ndarray, prev: np.ndarray, P1: float, P2: float) -> np.ndarray:
    m = prev.min(axis=1, keepdims=True)
    best = prev.copy()
    np.minimum(best[:, 1:], prev[:, :-1] + P1, out=best[:, 1:])
    np.minimum(best[:, :-1], prev[:, 1:] + P1, out=best[:, :-1])
    np.minimum(best, m + P2, out=best)
    return C_t + best - m


def sgm(cost: np.ndarray, P1: float, P2: float, paths: int = 8) -> np.ndarray:
    """Sum of path costs ``L_r`` over 4 or 8 directions (see module docstring)."""
    if paths not in (4, 8):
        raise ValueError("paths must be 4 or 8")
    C = np.ascontiguousarray(cost, np.float32)
    H, W, D = C.shape
    S = np.zeros_like(C)
    for dx, dy in (PATHS_4 if paths == 4 else PATHS_8):
        if dx != 0:  # sweep over columns; dy shifts the previous column by one row
            cols = range(W) if dx > 0 else range(W - 1, -1, -1)
            prev = None
            for u in cols:
                Ct = C[:, u, :]
                if prev is None:
                    cur = Ct.copy()
                else:
                    if dy == 0:
                        cur = _step(Ct, prev, P1, P2)
                    else:
                        ps = np.roll(prev, dy, axis=0)
                        cur = _step(Ct, ps, P1, P2)
                        edge = 0 if dy > 0 else H - 1  # path starts at the image border
                        cur[edge] = Ct[edge]
                S[:, u, :] += cur
                prev = cur
        else:  # vertical sweep over rows
            rows = range(H) if dy > 0 else range(H - 1, -1, -1)
            prev = None
            for v in rows:
                Ct = C[v]
                cur = Ct.copy() if prev is None else _step(Ct, prev, P1, P2)
                S[v] += cur
                prev = cur
    return S


# ----------------------------------------------------------------------------- disparity selection
def _subpixel(vol: np.ndarray, k: np.ndarray) -> np.ndarray:
    D = vol.shape[2]
    kc = np.clip(k, 1, D - 2)
    c0 = np.take_along_axis(vol, kc[..., None], 2)[..., 0]
    cm = np.take_along_axis(vol, (kc - 1)[..., None], 2)[..., 0]
    cp = np.take_along_axis(vol, (kc + 1)[..., None], 2)[..., 0]
    den = cm - 2 * c0 + cp
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den > 0, (cm - cp) / (2 * den), 0.0)
    off = np.clip(off, -0.5, 0.5)
    off[(k == 0) | (k == D - 1)] = 0.0
    return off


def _right_wta(vol: np.ndarray, d_min: int, invalid_cost: float) -> np.ndarray:
    """Best disparity of every right pixel, read from the left volume.

    Right pixel ``u_r`` with label ``k`` is left pixel ``u_r + d``, ``d = d_min + k``,
    i.e. ``C_r(v, u_r, k) = C(v, u_r + d, k)``.
    """
    H, W, D = vol.shape
    best = np.full((H, W), np.inf, np.float32)
    arg = np.full((H, W), -1, np.int32)
    for k in range(D):
        d = d_min + k
        # right pixel u_r corresponds to left pixel u_r + d
        sl = np.full((H, W), np.inf, np.float32)
        lo, hi = max(0, -d), min(W, W - d)
        if hi > lo:
            sl[:, lo:hi] = vol[:, lo + d: hi + d, k]
        better = sl < best
        best[better] = sl[better]
        arg[better] = k
    out = (arg + d_min).astype(np.float32)
    out[(arg < 0) | (best >= invalid_cost)] = np.nan
    return out


def select_disparity(vol: np.ndarray, d_min: int, uniqueness: float = 0.0, lr_check_px: float | None = 1.0,
                     invalid_cost: float | None = None, subpixel: bool = True) -> np.ndarray:
    """Disparity map (float32, NaN = no estimate) from a cost volume.

    ``uniqueness``: reject when the best cost exceeds ``(1 - uniqueness)`` times the best
    cost outside ``k +- 1`` (0 disables). ``lr_check_px``: reject when the right
    disparity at ``u - d`` differs by more than this (None disables).
    """
    H, W, D = vol.shape
    bad = float(np.max(vol)) if invalid_cost is None else invalid_cost
    k = np.argmin(vol, axis=2)
    c0 = np.take_along_axis(vol, k[..., None], 2)[..., 0]
    disp = (k + d_min).astype(np.float32)
    if subpixel:
        disp = disp + _subpixel(vol, k).astype(np.float32)
    invalid = c0 >= bad
    if uniqueness > 0:
        masked = vol.copy()
        for off in (-1, 0, 1):
            kk = np.clip(k + off, 0, D - 1)
            np.put_along_axis(masked, kk[..., None], np.inf, 2)
        second = masked.min(axis=2)
        invalid |= c0 > (1.0 - uniqueness) * second
    if lr_check_px is not None:
        dr = _right_wta(vol, d_min, bad)
        u = np.arange(W)[None, :]
        ur = np.rint(u - (k + d_min)).astype(int)
        inside = (ur >= 0) & (ur < W)
        drs = np.full((H, W), np.nan, np.float32)
        rows = np.broadcast_to(np.arange(H)[:, None], (H, W))
        drs[inside] = dr[rows[inside], ur[inside]]
        with np.errstate(invalid="ignore"):
            invalid |= ~(np.abs(drs - (k + d_min)) <= lr_check_px)
    disp[invalid] = np.nan
    return disp


def opencv_sgbm(left: np.ndarray, right: np.ndarray, d_min: int, num_disp: int, block: int = 5,
                p1_factor: int = 8, p2_factor: int = 32, uniqueness: int = 10, disp12_max_diff: int = 1,
                mode: str = "hh") -> np.ndarray:
    """Reference: OpenCV StereoSGBM (8-bit inputs); NaN where OpenCV reports no disparity."""
    nd = int(np.ceil(num_disp / 16) * 16)
    m = {"sgbm": cv2.STEREO_SGBM_MODE_SGBM, "hh": cv2.STEREO_SGBM_MODE_HH,
         "3way": cv2.STEREO_SGBM_MODE_SGBM_3WAY}[mode]
    sg = cv2.StereoSGBM_create(minDisparity=int(d_min), numDisparities=nd, blockSize=block,
                               P1=p1_factor * block * block, P2=p2_factor * block * block,
                               disp12MaxDiff=disp12_max_diff, uniquenessRatio=uniqueness,
                               speckleWindowSize=0, mode=m)
    L = np.clip(np.rint(left), 0, 255).astype(np.uint8)
    R = np.clip(np.rint(right), 0, 255).astype(np.uint8)
    raw = sg.compute(L, R).astype(np.float32)
    out = raw / 16.0
    out[raw <= (d_min - 1) * 16] = np.nan
    return out
