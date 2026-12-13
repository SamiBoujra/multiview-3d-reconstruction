"""2D observation plots and synthetic point-visualisation images."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from mv3d.datasets.schema import MultiViewDataset
from mv3d.visualization.style import CAMERAS, OUTLIER, POINTS, TEXT_2, apply_style, plt, save

POINT_IMAGE_LABEL = "SYNTHETIC POINT VISUALISATION - not an RGB rendering"


def _cam_obs(ds: MultiViewDataset, camera_id: int):
    o = ds.observations
    m = o.camera_ids == camera_id
    return o.uv[m], o.uv_gt[m], o.is_outlier[m]


def plot_observation_grid(ds: MultiViewDataset, path, ncols: int = 4) -> None:
    """One panel per camera: measured observations in image coordinates."""
    apply_style()
    n = ds.num_cameras
    nrows = math.ceil(n / ncols)
    cam0 = ds.cameras[0]
    aspect = cam0.height / cam0.width
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, (3.2 * aspect + 0.7) * nrows + 0.8),
                             squeeze=False, sharex=True, sharey=True)
    any_out = bool(ds.observations.is_outlier.any())
    for ax, cam in zip(axes.flat, ds.cameras):
        uv, _, out = _cam_obs(ds, cam.camera_id)
        ax.scatter(uv[~out, 0], uv[~out, 1], s=2, c=POINTS, linewidths=0)
        if out.any():
            ax.scatter(uv[out, 0], uv[out, 1], s=12, c=OUTLIER, marker="x", linewidths=0.8)
        ax.add_patch(plt.Rectangle((-0.5, -0.5), cam.width, cam.height, fill=False, ec=TEXT_2, lw=0.8))
        ax.set_xlim(-0.5, cam.width - 0.5)
        ax.set_ylim(cam.height - 0.5, -0.5)  # v grows downwards
        ax.set_aspect("equal")
        ax.set_title(f"camera {cam.camera_id}  ({len(uv)} obs)", fontsize=9)
        ax.grid(False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("u [px]")
    for ax in axes[:, 0]:
        ax.set_ylabel("v [px]")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, color=POINTS, label="observation (inlier)")]
    if any_out:
        handles.append(plt.Line2D([], [], ls="", marker="x", ms=6, color=OUTLIER, label="outlier"))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    sigma = ds.metadata.get("noise_sigma_px", 0.0)
    fig.suptitle(f"Projected 2D observations per camera (sigma = {sigma:g} px, zero-based pixel coordinates)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, path)


def plot_visibility_histogram(ds: MultiViewDataset, path) -> None:
    """Left: observations per camera. Right: track-length distribution."""
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ids = [c.camera_id for c in ds.cameras]
    per_cam = ds.visibility.sum(axis=1)
    a1.bar(ids, per_cam, color=CAMERAS, width=0.7)
    a1.axhline(ds.num_points, color=TEXT_2, lw=1, ls="--")
    a1.text(ids[-1] + 0.4, ds.num_points, f"N = {ds.num_points}", va="bottom", ha="right", color=TEXT_2, fontsize=8)
    for i, v in zip(ids, per_cam):
        a1.text(i, v, str(int(v)), ha="center", va="bottom", fontsize=8, color=TEXT_2)
    a1.set_xticks(ids)
    a1.set_xlabel("camera id")
    a1.set_ylabel("visible observations [count]")
    a1.set_ylim(0, ds.num_points * 1.12)
    a1.set_title("Visible observations per camera")
    a1.grid(axis="x", visible=False)

    track = ds.visibility.sum(axis=0)
    bins = np.arange(-0.5, ds.num_cameras + 1.5)
    a2.hist(track, bins=bins, color=POINTS, rwidth=0.8)
    a2.set_xticks(range(ds.num_cameras + 1))
    a2.set_xlabel("track length [number of cameras observing a point]")
    a2.set_ylabel("points [count]")
    a2.set_title(f"Track length (mean {track.mean():.2f})")
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, path)


def plot_noise_histogram(ds: MultiViewDataset, path) -> bool:
    """Histogram of (uv - uv_gt) for inliers, with the configured Gaussian overlaid.

    Returns ``False`` (and writes nothing) when the dataset has no noise.
    """
    sigma = float(ds.metadata.get("noise_sigma_px", 0.0))
    o = ds.observations
    inl = ~o.is_outlier
    r = o.uv[inl] - o.uv_gt[inl]
    if sigma <= 0 or r.size == 0:
        return False
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    lim = 4.5 * sigma
    bins = np.linspace(-lim, lim, 61)
    x = np.linspace(-lim, lim, 400)
    pdf = np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    for ax, k, name in zip(axes, (0, 1), ("u", "v")):
        ax.hist(r[:, k], bins=bins, density=True, color=POINTS, rwidth=0.9,
                label=f"empirical (n={len(r)}, std={r[:, k].std():.3f} px)")
        ax.plot(x, pdf, color="#191919", lw=1.5, label=f"N(0, {sigma:g}$^2$) configured")
        ax.set_xlabel(f"{name} - {name}$_{{gt}}$ [px]")
        ax.set_title(f"Observation noise, {name} component")
        ax.set_ylim(0, 1.45 / (sigma * np.sqrt(2 * np.pi)))  # headroom for the legend
        ax.legend(loc="upper left")
    axes[0].set_ylabel("probability density [1/px]")
    fig.tight_layout()
    save(fig, path)
    return True


def render_point_images(ds: MultiViewDataset, out_dir, radius_px: int = 2) -> list[Path]:
    """Write one PNG per camera with measured observations drawn as dots.

    These are **point visualisations** for inspection only: black dots on a
    white canvas, outliers as red crosses, with a banner stating that they are
    not RGB renderings. They are not suitable for feature-detector evaluation.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for cam in ds.cameras:
        img = np.full((cam.height, cam.width, 3), 255, np.uint8)
        uv, _, outl = _cam_obs(ds, cam.camera_id)
        for (u, v), is_out in zip(uv, outl):
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            c = (int(round(u)), int(round(v)))
            if is_out:
                cv2.drawMarker(img, c, (71, 70, 236), cv2.MARKER_TILTED_CROSS, 7, 1, cv2.LINE_AA)
            else:
                cv2.circle(img, c, radius_px, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (cam.width - 1, 18), (235, 235, 235), -1)
        cv2.putText(img, f"{POINT_IMAGE_LABEL} | cam {cam.camera_id}", (4, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
        p = out / f"cam_{cam.camera_id:03d}_points.png"
        if not cv2.imwrite(str(p), img):
            raise OSError(f"failed to write {p}")
        paths.append(p)
    (out / "README.txt").write_text(
        "These PNGs are synthetic POINT VISUALISATIONS of the 2D observations (dots on a white canvas).\n"
        "They are NOT realistic RGB renderings and must not be used to evaluate SIFT or other\n"
        "feature detectors. The top 19 pixel rows carry a text banner.\n", encoding="utf-8")
    return paths
