"""Supervised rectified stereo pairs from randomized synthetic scenes (Phase 6).

Every pair is rendered with the Phase 3 renderer (:mod:`mv3d.datasets.rendered`), so
images, depth and face ids are exact. No PyTorch is needed here.

Rig. The right camera has the left camera's rotation and intrinsics and its centre is
moved by ``B`` along the left camera's x axis (``c_R = c_L + B r_1``, i.e.
``t_R = t_L - (B, 0, 0)``). The pair is therefore rectified by construction, with
identical principal points, so for a surface point at depth ``Z`` (same in both cameras)

    d = u_L - u_R = f B / Z,        v_L = v_R          (doffs = 0).

The disparity is positive (the match lies to the left in the right image), as in
:mod:`mv3d.stereo` and the Middlebury convention. :func:`render_pair` checks the
formula against the exact projection of the back-projected point into the right camera
(:func:`mv3d.datasets.rendered.transfer`) and records the largest deviation.

Masks (left image, pixel centres):

* ``depth`` finite: a surface is seen (background otherwise);
* ``valid``: the point is visible in the right camera (inside the image, not occluded,
  exact ray casting) - the supervision and evaluation mask;
* ``occluded``: surface pixels that are not ``valid`` (occluded or out of the right image).

Scene families (``family``):

* ``base``: boxes resting on the ground with a random yaw, plus floating slanted panels
  (tilt <= 40 deg); textures from :func:`mv3d.datasets.rendered.procedural_texture`;
* ``geometry``: unseen geometry - boxes rotated in 3D (pitch/roll 20-45 deg, partly
  floating) and steep panels (tilt 50-80 deg); same texture model as ``base``;
* ``texture``: ``base`` geometry with an unseen texture model (sums of gratings, dots
  and checkers instead of smoothed noise and filled shapes).

Each face gets a texture class: 0 textured, 1 weak (contrast x 0.05-0.15), 2 uniform
(constant), 3 repeated (a small patch tiled); probabilities 0.55/0.15/0.15/0.15, the ground
excluding uniform. The per-pixel class is stored so that
errors can be split by class.

Photometry per pair: random light direction and ambient term (Lambertian shading,
constant per face), background grey level, Gaussian defocus of both images
(sigma 0-1 px), a right/left exposure gain (0.9-1.1), and sensor noise (0.5-3 grey
levels), applied in that order before rounding to uint8.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.core.rng import stream_rng
from mv3d.datasets.rendered import Face, _raster, procedural_texture, transfer

TEXTURE_CLASSES = ("textured", "weak", "uniform", "repeated")
FAMILIES = ("base", "geometry", "texture")
GENERATOR_VERSION = 1


# --------------------------------------------------------------------------- textures
def _grating_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Unseen texture model: sum of oriented sinusoidal gratings, a checker and dots."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(2, 4))):
        a = rng.uniform(0, np.pi)
        period = rng.uniform(6, 40)
        img += np.sin(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / period + rng.uniform(0, 2 * np.pi))
    cs = rng.uniform(15, 60)
    img += 0.8 * (((xx // cs) + (yy // cs)) % 2 * 2 - 1)
    img = 128 + 25 * img / (img.std() + 1e-9)
    for _ in range(int(h * w / 2500)):
        cv2.circle(img, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(1, 4)),
                   float(rng.uniform(0, 255)), -1)
    return np.clip(img, 0, 255).astype(np.float32)


def make_texture(kind: int, h: int, w: int, rng: np.random.Generator, model: str, density: float,
                 fine_noise: float) -> np.ndarray:
    """Texture of class ``kind`` (index into :data:`TEXTURE_CLASSES`)."""
    def base(hh, ww):
        if model == "grating":
            return _grating_texture(hh, ww, rng)
        return procedural_texture(hh, ww, rng, max(2, int(density * hh * ww / 300.0 ** 2)), fine_noise)

    if kind == 0:
        return base(h, w)
    if kind == 1:
        t = base(h, w)
        return (t.mean() + (t - t.mean()) * rng.uniform(0.05, 0.15)).astype(np.float32)
    if kind == 2:
        return np.full((h, w), rng.uniform(40, 220), np.float32)
    p = int(rng.integers(10, 41))
    tile = base(p, p)
    return np.tile(tile, (h // p + 1, w // p + 1))[:h, :w].copy()


# --------------------------------------------------------------------------- scenes
def _rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def sample_scene(seed: int, family: str) -> dict[str, Any]:
    """Random scene description (JSON-serialisable)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    rng = stream_rng(seed, "stereo_scene")
    ground_z = -0.6
    spec: dict[str, Any] = {
        "seed": int(seed), "family": family,
        "ground": {"z_m": ground_z, "half_size_m": float(rng.uniform(2.0, 3.0))},
        "texture_model": "grating" if family == "texture" else "procedural",
        "texture_px_per_m": 300.0,
        "shape_density": float(rng.uniform(10, 120)),  # shapes per m^2
        "fine_noise_dn": float(rng.choice([0.0, 0.0, rng.uniform(0, 6)])),
        "class_probs": [0.55, 0.15, 0.15, 0.15],
        "light_dir": None, "ambient": float(rng.uniform(0.3, 0.7)),
        "background": float(rng.uniform(40, 200)),
        "boxes": [], "panels": [],
    }
    el, az = rng.uniform(np.radians(30), np.radians(80)), rng.uniform(0, 2 * np.pi)
    spec["light_dir"] = [float(np.cos(el) * np.cos(az)), float(np.cos(el) * np.sin(az)), float(np.sin(el))]
    for _ in range(int(rng.integers(1, 6))):
        size = rng.uniform(0.2, 1.2, 3)
        yaw = rng.uniform(-np.pi, np.pi)
        if family == "geometry":
            pitch = rng.choice([-1, 1]) * rng.uniform(np.radians(20), np.radians(45))
            roll = rng.choice([-1, 1]) * rng.uniform(np.radians(20), np.radians(45))
            lift = rng.uniform(0.0, 0.5)
            z = ground_z + 0.5 * float(np.linalg.norm(size)) + lift
        else:
            pitch = roll = 0.0
            z = ground_z + size[2] / 2
        xy = rng.uniform(-1.5, 1.5, 2)
        spec["boxes"].append({"center_m": [float(xy[0]), float(xy[1]), float(z)], "size_m": size.tolist(),
                              "ypr_rad": [float(yaw), float(pitch), float(roll)]})
    for _ in range(int(rng.integers(0, 3))):
        tilt = rng.uniform(np.radians(50), np.radians(80)) if family == "geometry" else rng.uniform(0, np.radians(40))
        xy = rng.uniform(-1.5, 1.5, 2)
        spec["panels"].append({"center_m": [float(xy[0]), float(xy[1]), float(ground_z + rng.uniform(0.4, 1.4))],
                               "size_m": rng.uniform(0.4, 1.2, 2).tolist(),
                               "yaw_rad": float(rng.uniform(-np.pi, np.pi)), "tilt_rad": float(tilt)})
    return spec


def build_faces(spec: dict[str, Any]) -> tuple[list[Face], list[int]]:
    """Faces of the scene and the texture class of each face."""
    rng = stream_rng(int(spec["seed"]), "stereo_textures")
    ppm = float(spec["texture_px_per_m"])
    light = np.asarray(spec["light_dir"], float)
    amb = float(spec["ambient"])
    probs = np.asarray(spec["class_probs"], float)
    faces: list[Face] = []
    classes: list[int] = []

    def add(center, normal, u, su, sv, name):
        pr = probs
        if name == "ground":  # no uniform ground (a degenerate, image-filling case)
            pr = np.where(np.arange(4) == 2, 0.0, probs)
            pr = pr / pr.sum()
        kind = int(rng.choice(4, p=pr))
        normal, u = np.asarray(normal, float), np.asarray(u, float)
        v = np.cross(normal, u)
        w = max(2, int(round(su * ppm)) + 1)
        h = max(2, int(round(sv * ppm)) + 1)
        tex = make_texture(kind, h, w, rng, spec["texture_model"], spec["shape_density"], spec["fine_noise_dn"])
        P0 = np.asarray(center, float) - u * su / 2 - v * sv / 2
        f = Face(P0, u * su / (w - 1), v * sv / (h - 1), tex, amb + (1 - amb) * max(0.0, float(normal @ light)), name)
        assert np.allclose(f.normal, normal)
        faces.append(f)
        classes.append(kind)

    g = spec["ground"]
    hs = float(g["half_size_m"])
    add([0, 0, g["z_m"]], [0, 0, 1.0], [1.0, 0, 0], 2 * hs, 2 * hs, "ground")
    for bi, b in enumerate(spec["boxes"]):
        R = _rot(*b["ypr_rad"])
        c = np.asarray(b["center_m"], float)
        sx, sy, sz = b["size_m"]
        ex, ey, ez = R[:, 0], R[:, 1], R[:, 2]
        defs = [(c + ez * sz / 2, ez, ex, sx, sy, "top"), (c + ex * sx / 2, ex, ey, sy, sz, "+x"),
                (c - ex * sx / 2, -ex, ey, sy, sz, "-x"), (c + ey * sy / 2, ey, ex, sx, sz, "+y"),
                (c - ey * sy / 2, -ey, ex, sx, sz, "-y")]
        if abs(b["ypr_rad"][1]) > 0 or abs(b["ypr_rad"][2]) > 0:
            defs.append((c - ez * sz / 2, -ez, ex, sx, sy, "bottom"))
        for fc, n, u, su, sv, nm in defs:
            add(fc, n, u, su, sv, f"box{bi}{nm}")
    for pi, p in enumerate(spec["panels"]):
        R = _rot(p["yaw_rad"], 0.0, 0.0)
        n = R @ np.array([0.0, np.sin(p["tilt_rad"]), np.cos(p["tilt_rad"])])  # tilt from horizontal
        u = R[:, 0]
        add(p["center_m"], n, u, p["size_m"][0], p["size_m"][1], f"panel{pi}")
    return faces, classes


# --------------------------------------------------------------------------- rigs
def _look_at(center: np.ndarray, target: np.ndarray, roll: float) -> np.ndarray:
    z = target - center
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0, 0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_wc = np.column_stack([x, y, z])  # columns: camera axes in the world (y down)
    c, s = np.cos(roll), np.sin(roll)
    return (R_wc @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])).T  # R_cw


def sample_rig(seed: int, index: int, spec: dict[str, Any], width: int = 640, height: int = 480,
               baseline_m: float | None = None) -> tuple[PinholeCamera, PinholeCamera, dict[str, Any]]:
    """Left/right cameras of rig ``index`` of a scene (independent random stream per rig).

    ``baseline_m`` overrides the sampled baseline (the random draws are unchanged, so
    the viewpoint and photometry stay the same)."""
    rng = stream_rng(seed, f"stereo_rig{index}")
    f = float(rng.uniform(600, 900))
    K = Intrinsics(f, f, (width - 1) / 2, (height - 1) / 2, width, height)
    dist = rng.uniform(2.5, 6.0)
    el, az = rng.uniform(np.radians(15), np.radians(50)), rng.uniform(0, 2 * np.pi)
    target = np.array([*rng.uniform(-0.8, 0.8, 2), spec["ground"]["z_m"] + rng.uniform(0.0, 0.6)])
    center = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    R = _look_at(center, target, rng.uniform(np.radians(-5), np.radians(5)))
    B = float(rng.uniform(0.05, 0.3))
    if baseline_m is not None:
        B = float(baseline_m)
    left = PinholeCamera(K, R, -R @ center)
    right = left.with_pose(R, left.t_cw - np.array([B, 0.0, 0.0]))
    photo = {"blur_sigma_px": float(rng.uniform(0.0, 1.0)), "right_gain": float(rng.uniform(0.9, 1.1)),
             "noise_sigma_dn": float(rng.uniform(0.5, 3.0))}
    meta = {"focal_px": f, "baseline_m": B, "distance_m": float(dist), "R_cw": R.tolist(),
            "t_cw": left.t_cw.tolist(), "photometry": photo}
    return left, right, meta


# --------------------------------------------------------------------------- rendering
def _render(faces, cam, background, supersample=2):
    k = supersample
    K = cam.intrinsics
    hi = Intrinsics(K.fx * k, K.fy * k, k * (K.cx + 0.5) - 0.5, k * (K.cy + 0.5) - 0.5, K.width * k, K.height * k)
    img_hi, _, fid_hi = _raster(faces, PinholeCamera(hi, cam.R_cw, cam.t_cw))
    img_hi[fid_hi < 0] = background
    return cv2.resize(img_hi, (K.width, K.height), interpolation=cv2.INTER_AREA)


@dataclass
class StereoSample:
    left: np.ndarray  # (H, W) uint8
    right: np.ndarray
    disparity: np.ndarray  # (H, W) float32, NaN where no surface
    depth: np.ndarray  # (H, W) float32, inf on background
    valid: np.ndarray  # (H, W) bool
    occluded: np.ndarray  # (H, W) bool
    texture_class: np.ndarray  # (H, W) int8, -1 background
    face_id: np.ndarray  # (H, W) int16
    meta: dict[str, Any]


def textureless_fraction(img: np.ndarray, mask: np.ndarray, window: int = 7, std: float = 4.0) -> float:
    x = img.astype(np.float32)
    m = cv2.blur(x, (window, window))
    s = np.sqrt(np.maximum(cv2.blur(x * x, (window, window)) - m * m, 0))
    return float((s[mask] < std).mean()) if mask.any() else float("nan")


def render_pair(spec: dict[str, Any], rig_index: int, width: int = 640, height: int = 480,
                faces_classes=None, baseline_m: float | None = None) -> StereoSample:
    faces, classes = faces_classes if faces_classes is not None else build_faces(spec)
    left, right, meta = sample_rig(int(spec["seed"]), rig_index, spec, width, height, baseline_m)
    bg = float(spec["background"])
    L = _render(faces, left, bg)
    R = _render(faces, right, bg)
    ph = meta["photometry"]
    rng = stream_rng(int(spec["seed"]), f"stereo_noise{rig_index}")
    if ph["blur_sigma_px"] > 0.05:
        L = cv2.GaussianBlur(L, (0, 0), ph["blur_sigma_px"])
        R = cv2.GaussianBlur(R, (0, 0), ph["blur_sigma_px"])
    R = R * ph["right_gain"]
    L = L + rng.normal(0, ph["noise_sigma_dn"], L.shape)
    R = R + rng.normal(0, ph["noise_sigma_dn"], R.shape)
    L8 = np.clip(np.rint(L), 0, 255).astype(np.uint8)
    R8 = np.clip(np.rint(R), 0, 255).astype(np.uint8)

    _, depth, fid = _raster(faces, left)
    f, B = meta["focal_px"], meta["baseline_m"]
    surf = np.isfinite(depth)
    disp = np.full(depth.shape, np.nan, np.float32)
    disp[surf] = (f * B / depth[surf]).astype(np.float32)
    vv, uu = np.mgrid[0:height, 0:width]
    uv = np.column_stack([uu.ravel(), vv.ravel()]).astype(float)
    uv_r, vis = transfer(faces, left, right, uv, occlusion_tol=1e-3)
    vis = vis.reshape(height, width) & surf
    # check d = fB/Z and equal rows against the exact projection
    sel = vis.ravel()
    du = (uv[sel, 0] - uv_r[sel, 0]) - disp.ravel()[sel]
    dv = uv[sel, 1] - uv_r[sel, 1]
    cls_lut = np.array(classes + [-1], np.int8)
    tclass = cls_lut[np.where(fid >= 0, fid, len(classes))]
    meta = meta | {
        "max_disparity_formula_error_px": float(np.abs(du).max()) if du.size else 0.0,
        "max_row_error_px": float(np.abs(dv).max()) if dv.size else 0.0,
        "surface_fraction": float(surf.mean()), "valid_fraction": float(vis.mean()),
        "occluded_fraction": float((surf & ~vis).mean()),
        "disparity_max_px": float(np.nanmax(disp)) if surf.any() else 0.0,
        "textureless_fraction": textureless_fraction(L8, surf),
        "class_fractions": {n: float((tclass == i).sum() / max(surf.sum(), 1)) for i, n in enumerate(TEXTURE_CLASSES)},
        "rig_index": int(rig_index),
    }
    return StereoSample(L8, R8, disp, depth.astype(np.float32), vis, surf & ~vis, tclass, fid.astype(np.int16), meta)


# --------------------------------------------------------------------------- storage
def save_sample(path, s: StereoSample) -> None:
    np.savez_compressed(path, left=s.left, right=s.right, disparity=s.disparity, depth=s.depth, valid=s.valid,
                        occluded=s.occluded, texture_class=s.texture_class, face_id=s.face_id,
                        meta=np.array(json.dumps(s.meta)))


def load_sample(path) -> StereoSample:
    with np.load(path) as z:
        return StereoSample(z["left"], z["right"], z["disparity"], z["depth"], z["valid"], z["occluded"],
                            z["texture_class"], z["face_id"], json.loads(str(z["meta"])))


def texture_hash(faces: list[Face]) -> str:
    """Fingerprint of all face textures (to check that no texture instance is shared)."""
    h = hashlib.sha1()
    for f in faces:
        h.update(np.ascontiguousarray(f.texture[:64, :64]).tobytes())
    return h.hexdigest()[:16]
