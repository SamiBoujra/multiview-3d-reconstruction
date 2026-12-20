"""Rendered images of a textured synthetic scene with exact geometric ground truth.

Scene. Planar rectangles ("faces") in the world frame: a textured ground square and
the visible faces of a few boxes. Each face carries a procedural grey-level texture
(seeded) and a constant Lambertian shading factor, so a surface point has the same
intensity in every view (brightness constancy holds exactly before sensor noise).

Rendering (per camera, no external renderer). Every pixel centre is back-projected
onto the plane of every face: with the plane written as ``X = P0 + s e_s + t e_t``
(``s, t`` texture pixel coordinates) the map texture -> image is the homography
``H = K [R e_s | R e_t | R P0 + t]``, so ``(s, t) = H^-1 (u, v, 1)`` *exactly*. A pixel
belongs to the nearest face whose texture coordinates are inside the texture and
whose depth is positive (z-buffer). The intensity is sampled with bilinear
interpolation (``cv2.remap``). Images are rendered at ``supersample`` x the
resolution and reduced with area averaging, which approximates the pixel's area
integral and limits aliasing; the intrinsics of the high-resolution image are
chosen so the pixel-centre convention (zero-based centres) is preserved exactly:
``f_h = k f``, ``c_h = k (c + 0.5) - 0.5``.

Ground truth per image: depth ``Z_c`` (inf on background) and the face index per
pixel (-1 on background), both at the output resolution (evaluated at the pixel
centre, not averaged), plus the scene geometry for exact queries at sub-pixel
positions (:func:`surface_point`).

Sensor model: additive Gaussian noise (grey levels, seeded) then rounding to uint8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from mv3d.camera.pinhole import Intrinsics, PinholeCamera
from mv3d.core.rng import stream_rng


@dataclass
class Face:
    """Rectangle ``P0 + s e_s + t e_t``, ``0 <= s <= w-1``, ``0 <= t <= h-1`` (texture pixels)."""

    P0: np.ndarray  # (3,) world position of texture pixel (0, 0)
    e_s: np.ndarray  # (3,) world displacement per texture pixel along s
    e_t: np.ndarray  # (3,) world displacement per texture pixel along t
    texture: np.ndarray  # (h, w) float32 in [0, 255]
    shade: float = 1.0
    name: str = ""

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.e_s, self.e_t)
        return n / np.linalg.norm(n)

    @property
    def corners(self) -> np.ndarray:
        h, w = self.texture.shape
        return np.stack([self.P0, self.P0 + (w - 1) * self.e_s, self.P0 + (w - 1) * self.e_s + (h - 1) * self.e_t,
                         self.P0 + (h - 1) * self.e_t])


@dataclass
class RenderedView:
    camera: PinholeCamera
    image: np.ndarray  # (H, W) uint8
    depth: np.ndarray  # (H, W) float64, Z_c at pixel centres; inf = background
    face_id: np.ndarray  # (H, W) int16, -1 = background


@dataclass
class RenderedScene:
    faces: list[Face]
    views: list[RenderedView]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cameras(self) -> list[PinholeCamera]:
        return [v.camera for v in self.views]


# ----------------------------------------------------------------------------- textures
def procedural_texture(h: int, w: int, rng: np.random.Generator, num_shapes: int,
                       fine_noise: float = 0.0) -> np.ndarray:
    """Grey-level texture: multi-scale smoothed noise plus random shapes (corners, blobs).

    The shapes have uniform fill, so their interiors carry no texture. ``fine_noise``
    (grey levels) adds fine-grained noise (Gaussian, blurred by 1 texel) over everything,
    shapes included. It is off by default, and no random numbers are drawn for it then,
    so textures with ``fine_noise=0`` are identical to the Phase 3/4 ones.
    """
    img = np.zeros((h, w), np.float32)
    for sigma, amp in ((24.0, 0.5), (8.0, 0.3), (2.5, 0.2)):
        n = rng.normal(size=(h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), sigma)
        img += amp * n / (n.std() + 1e-9)
    img = 128.0 + 30.0 * img
    for _ in range(num_shapes):
        g = float(rng.uniform(20, 235))
        kind = rng.integers(3)
        cx, cy = int(rng.integers(w)), int(rng.integers(h))
        size = int(rng.integers(max(4, min(h, w) // 40), max(8, min(h, w) // 8)))
        if kind == 0:
            cv2.circle(img, (cx, cy), size, g, -1, lineType=cv2.LINE_AA)
        elif kind == 1:
            cv2.rectangle(img, (cx, cy), (cx + size, cy + int(size * rng.uniform(0.4, 1.6))), g, -1)
        else:
            pts = (np.array([cx, cy]) + rng.integers(-size, size, size=(int(rng.integers(3, 6)), 2))).astype(np.int32)
            cv2.fillPoly(img, [pts], g, lineType=cv2.LINE_AA)
    if fine_noise > 0:
        n = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 1.0)
        img += float(fine_noise) * n / (n.std() + 1e-9)
    return np.clip(img, 0, 255).astype(np.float32)


def _make_face(P0, u_dir, v_dir, size_u, size_v, px_per_m, rng, num_shapes, shade, name,
               fine_noise: float = 0.0) -> Face:
    w = max(2, int(round(size_u * px_per_m)) + 1)
    h = max(2, int(round(size_v * px_per_m)) + 1)
    e_s = np.asarray(u_dir, float) * size_u / (w - 1)
    e_t = np.asarray(v_dir, float) * size_v / (h - 1)
    return Face(np.asarray(P0, float), e_s, e_t, procedural_texture(h, w, rng, num_shapes, fine_noise), shade, name)


def _oriented_face(center, normal, u, size_u, size_v, px_per_m, rng, num_shapes, shade, name,
                   fine_noise: float = 0.0) -> Face:
    """Rectangle centred at ``center`` with outward ``normal``: ``e_s || u``, ``e_t || normal x u``,
    so that ``e_s x e_t`` points along ``normal``."""
    v = np.cross(normal, u)
    f = _make_face(center - u * size_u / 2 - v * size_v / 2, u, v, size_u, size_v, px_per_m, rng, num_shapes,
                   shade, name, fine_noise)
    assert np.allclose(f.normal, normal)
    return f


def build_scene_faces(scene: Mapping[str, Any], seed: int) -> list[Face]:
    """Ground square + box faces (bottom faces omitted: they lie on the ground)."""
    rng = stream_rng(seed, "render_textures")
    ppm = float(scene["texture_px_per_m"])
    nshape = int(scene["shapes_per_m2"])
    light = np.asarray(scene["light_dir"], float)
    light /= np.linalg.norm(light)
    amb = float(scene["ambient"])
    fine = float(scene.get("fine_noise_dn", 0.0))

    def shade(n):
        return amb + (1.0 - amb) * max(0.0, float(n @ light))

    faces: list[Face] = []
    g = scene["ground"]
    hs, z = float(g["half_size_m"]), float(g["z_m"])
    faces.append(_oriented_face(np.array([0.0, 0.0, z]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), 2 * hs, 2 * hs,
                                ppm, rng, int(nshape * 4 * hs * hs), shade(np.array([0, 0, 1.0])), "ground", fine))
    for bi, b in enumerate(scene["boxes"]):
        c = np.asarray(b["center_m"], float)
        sx, sy, sz = (float(v) for v in b["size_m"])
        a = np.radians(float(b.get("yaw_deg", 0.0)))
        ex = np.array([np.cos(a), np.sin(a), 0.0])
        ey = np.array([-np.sin(a), np.cos(a), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        # (centre of face, outward normal, in-plane u axis, size along u, size along n x u)
        defs = [
            (c + ez * sz / 2, ez, ex, sx, sy, "top"),
            (c + ex * sx / 2, ex, ey, sy, sz, "+x"),
            (c - ex * sx / 2, -ex, ey, sy, sz, "-x"),
            (c + ey * sy / 2, ey, ex, sx, sz, "+y"),
            (c - ey * sy / 2, -ey, ex, sx, sz, "-y"),
        ]
        for fc, n, u, su, sv, nm in defs:
            faces.append(_oriented_face(fc, n, u, su, sv, ppm, rng, max(4, int(nshape * su * sv)), shade(n),
                                        f"box{bi}{nm}", fine))
    return faces


# ----------------------------------------------------------------------------- rendering
def _face_homography(face: Face, cam: PinholeCamera) -> np.ndarray:
    """Texture (s, t, 1) -> image (u, v, 1) of ``cam``."""
    M = np.column_stack([cam.R_cw @ face.e_s, cam.R_cw @ face.e_t, cam.R_cw @ face.P0 + cam.t_cw])
    return cam.intrinsics.K @ M


def _raster(faces: Sequence[Face], cam: PinholeCamera, near: float = 1e-3):
    """Intensity, depth and face id at every pixel centre of ``cam`` (float images).

    Each face is evaluated only inside the bounding box of its projected corners when
    all corners are in front of the camera (a convex face then projects inside that
    box); otherwise on the full image.
    """
    W, H = cam.intrinsics.width, cam.intrinsics.height
    img = np.zeros((H, W), np.float32)
    depth = np.full((H, W), np.inf)
    fid = np.full((H, W), -1, np.int16)
    for i, f in enumerate(faces):
        Xc = cam.world_to_camera(f.corners)
        if np.all(Xc[:, 2] <= near):
            continue
        if np.all(Xc[:, 2] > near):
            p = cam.project(f.corners).uv
            u0, v0 = np.maximum(np.floor(p.min(0)).astype(int) - 1, 0)
            u1, v1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, [W - 1, H - 1])
            if u0 > u1 or v0 > v1:
                continue
        else:
            u0, v0, u1, v1 = 0, 0, W - 1, H - 1
        uu, vv = np.meshgrid(np.arange(u0, u1 + 1, dtype=np.float64), np.arange(v0, v1 + 1, dtype=np.float64))
        pix = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
        rays = pix @ cam.intrinsics.K_inv.T  # z = 1
        n_c = cam.R_cw @ f.normal
        d_c = n_c @ (cam.R_cw @ f.P0 + cam.t_cw)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = d_c / (rays @ n_c)
        st = pix @ np.linalg.inv(_face_homography(f, cam)).T
        with np.errstate(divide="ignore", invalid="ignore"):
            s, t = st[..., 0] / st[..., 2], st[..., 1] / st[..., 2]
        h, w = f.texture.shape
        sub_depth = depth[v0:v1 + 1, u0:u1 + 1]
        inside = (z > near) & (s >= 0) & (s <= w - 1) & (t >= 0) & (t <= h - 1) & (z < sub_depth)
        if not inside.any():
            continue
        vals = cv2.remap(f.texture, np.where(inside, s, -1).astype(np.float32),
                         np.where(inside, t, -1).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        img[v0:v1 + 1, u0:u1 + 1][inside] = vals[inside] * f.shade
        sub_depth[inside] = z[inside]
        fid[v0:v1 + 1, u0:u1 + 1][inside] = i
    return img, depth, fid


def render_view(faces: Sequence[Face], cam: PinholeCamera, supersample: int, background: float,
                noise_sigma: float, rng: np.random.Generator) -> RenderedView:
    k = int(supersample)
    K = cam.intrinsics
    hi = Intrinsics(K.fx * k, K.fy * k, k * (K.cx + 0.5) - 0.5, k * (K.cy + 0.5) - 0.5, K.width * k, K.height * k)
    img_hi, _, fid_hi = _raster(faces, PinholeCamera(hi, cam.R_cw, cam.t_cw))
    img_hi[fid_hi < 0] = background
    img = cv2.resize(img_hi, (K.width, K.height), interpolation=cv2.INTER_AREA) if k > 1 else img_hi
    _, depth, fid = _raster(faces, cam)  # ground truth at the output pixel centres
    if noise_sigma > 0:
        img = img + rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return RenderedView(cam, np.clip(np.rint(img), 0, 255).astype(np.uint8), depth, fid)


def render_scene(cfg: Mapping[str, Any], cameras: Sequence[PinholeCamera]) -> RenderedScene:
    """Render ``cameras`` with the ``render`` section of ``cfg`` (seeded by ``cfg['seed']``)."""
    r = cfg["render"]
    seed = int(cfg["seed"])
    faces = build_scene_faces(r["scene"], seed)
    rng = stream_rng(seed, "render_sensor_noise")
    views = [render_view(faces, c, r["supersample"], r["background"], r["sensor_noise_sigma"], rng) for c in cameras]
    return RenderedScene(faces, views, {"seed": seed, "render": dict(r)})


# ----------------------------------------------------------------------------- ground truth queries
def ground_truth_depth(faces: Sequence[Face], cam: PinholeCamera) -> tuple[np.ndarray, np.ndarray]:
    """Exact Z-depth (inf on background) and face index (-1) at every pixel centre of ``cam``.

    Works for any pinhole camera, e.g. a rectified one, so dense methods can be scored
    in the frame they produce their output in.
    """
    _, depth, fid = _raster(faces, cam)
    return depth, fid


def ray_face_hit(faces: Sequence[Face], cam: PinholeCamera, uv: np.ndarray, near: float = 1e-3):
    """Exact first intersection of the rays through ``uv (N, 2)`` with the scene.

    Returns ``(X_world (N, 3), face index (N,), depth (N,))``; NaN / -1 / inf for rays
    that hit only background.
    """
    uv = np.atleast_2d(np.asarray(uv, float))
    n = uv.shape[0]
    x = np.column_stack([uv, np.ones(n)]) @ cam.intrinsics.K_inv.T
    best = np.full(n, np.inf)
    fid = np.full(n, -1)
    for i, f in enumerate(faces):
        n_c = cam.R_cw @ f.normal
        d_c = n_c @ (cam.R_cw @ f.P0 + cam.t_cw)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = d_c / (x @ n_c)
        st = np.column_stack([uv, np.ones(n)]) @ np.linalg.inv(_face_homography(f, cam)).T
        with np.errstate(divide="ignore", invalid="ignore"):
            s, t = st[:, 0] / st[:, 2], st[:, 1] / st[:, 2]
        h, w = f.texture.shape
        hit = (z > near) & (s >= 0) & (s <= w - 1) & (t >= 0) & (t <= h - 1) & (z < best)
        best[hit] = z[hit]
        fid[hit] = i
    X = np.full((n, 3), np.nan)
    ok = fid >= 0
    X[ok] = (x[ok] * best[ok, None] - cam.t_cw) @ cam.R_cw  # R^T (X_c - t)
    return X, fid, best


def transfer(faces: Sequence[Face], cam_a: PinholeCamera, cam_b: PinholeCamera, uv_a: np.ndarray,
             occlusion_tol: float = 1e-6):
    """Ground-truth position in ``cam_b`` of the scene point seen at ``uv_a`` in ``cam_a``.

    Returns ``(uv_b (N, 2), visible (N,))``: ``visible`` is False for background, points
    behind ``cam_b``, outside its image, or occluded (the first surface hit by ``cam_b``'s
    ray is closer than the point by more than ``occlusion_tol`` relative depth).
    """
    X, fid, _ = ray_face_hit(faces, cam_a, uv_a)
    n = X.shape[0]
    uv_b = np.full((n, 2), np.nan)
    vis = np.zeros(n, bool)
    ok = fid >= 0
    if ok.any():
        p = cam_b.project(X[ok])
        uv_b[ok] = p.uv
        inb = p.in_front & cam_b.intrinsics.in_image(np.where(np.isfinite(p.uv), p.uv, -1.0))
        idx = np.flatnonzero(ok)[inb]
        if idx.size:
            _, _, zb = ray_face_hit(faces, cam_b, uv_b[idx])
            zx = cam_b.world_to_camera(X[idx])[:, 2]
            vis[idx] = zb >= zx * (1.0 - occlusion_tol) - 1e-9
    return uv_b, vis


def point_to_surface_distance(faces: Sequence[Face], X: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point ``X (N, 3)`` to the nearest face (rectangle)."""
    X = np.atleast_2d(np.asarray(X, float))
    best = np.full(X.shape[0], np.inf)
    for f in faces:
        h, w = f.texture.shape
        A = np.column_stack([f.e_s, f.e_t])  # (3, 2), orthogonal columns
        st = np.linalg.lstsq(A, (X - f.P0).T, rcond=None)[0].T
        st[:, 0] = np.clip(st[:, 0], 0, w - 1)
        st[:, 1] = np.clip(st[:, 1], 0, h - 1)
        d = np.linalg.norm(X - (f.P0 + st @ A.T), axis=1)
        best = np.minimum(best, d)
    return best
