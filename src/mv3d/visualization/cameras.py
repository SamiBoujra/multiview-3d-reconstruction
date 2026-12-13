"""3D and top-down plots of cameras and point clouds, plus a static HTML viewer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mv3d.datasets.schema import Camera, MultiViewDataset
from mv3d.visualization.style import CAMERAS, POINTS, TARGET, TEXT_2, apply_style, plt, save


def frustum_corners_w(cam: Camera, depth_m: float) -> np.ndarray:
    """World coordinates of the 4 image-corner rays at camera depth ``depth_m``.

    Order: top-left, top-right, bottom-right, bottom-left (pixel-centre corners
    (0,0), (W-1,0), (W-1,H-1), (0,H-1)). Back-projection uses the pinhole
    model: X_c = d [(u-cx)/fx, (v-cy)/fy, 1]; X_w = C_w + R_cw^T X_c.
    """
    W, H = cam.width, cam.height
    uv = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float64)
    xc = np.stack([(uv[:, 0] - cam.cx) / cam.fx, (uv[:, 1] - cam.cy) / cam.fy, np.ones(4)], axis=1) * depth_m
    return cam.center_w[None, :] + xc @ cam.R_cw


def _set_equal_3d(ax, pts: np.ndarray) -> None:
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))


def plot_scene_3d(ds: MultiViewDataset, path, frustum_depth_m: float = 0.6,
                  target=(0.0, 0.0, 0.0)) -> None:
    apply_style()
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(projection="3d")
    P = ds.points3d
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=4, c=POINTS, depthshade=False, label=f"GT points (N={ds.num_points})")
    allpts = [P]
    for cam in ds.cameras:
        C = cam.center_w
        F = frustum_corners_w(cam, frustum_depth_m)
        for k in range(4):
            ax.plot(*np.stack([C, F[k]]).T, color=CAMERAS, lw=0.9)
        ring = np.vstack([F, F[:1]])
        ax.plot(*ring.T, color=CAMERAS, lw=0.9)
        ax.plot(*F[:2].T, color=CAMERAS, lw=2.6)  # thick edge = image top (v = 0)
        ax.text(*(C + 0.15 * (C - np.asarray(target)) / np.linalg.norm(C - target)),
                str(cam.camera_id), color=TEXT_2, fontsize=8)
        allpts += [C[None], F]
    ax.scatter(*np.asarray(target)[:, None], marker="+", s=80, c=TARGET, label="look-at target")
    ax.plot([], [], color=CAMERAS, lw=0.9, label=f"camera frustums (C={ds.num_cameras}); thick edge = image top")
    _set_equal_3d(ax, np.vstack(allpts))
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Ground-truth points and cameras (world frame)")
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left")
    save(fig, path)


def plot_topdown(ds: MultiViewDataset, path, arrow_len_m: float = 0.8) -> None:
    """Top-down (X-Y) view: camera centres, optical axes and point footprint."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    P = ds.points3d
    ax.scatter(P[:, 0], P[:, 1], s=3, c=POINTS, alpha=0.6, label="GT points (projected on X-Y)")
    Cs = np.stack([c.center_w for c in ds.cameras])
    closed = np.vstack([Cs, Cs[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=CAMERAS, lw=0.8, ls="--", label="orbit (camera order)")
    ax.scatter(Cs[:, 0], Cs[:, 1], s=40, c=CAMERAS, zorder=3, edgecolors="white", linewidths=1.5,
               label="camera centres $C_w$")
    for cam, C in zip(ds.cameras, Cs):
        z = cam.R_cw[2]  # optical axis in world coordinates (3rd row of R_cw)
        ax.annotate("", xy=C[:2] + arrow_len_m * z[:2] / max(np.linalg.norm(z[:2]), 1e-12), xytext=C[:2],
                    arrowprops=dict(arrowstyle="->", color=CAMERAS, lw=1.2))
        ax.annotate(f"{cam.camera_id}", C[:2], textcoords="offset points",
                    xytext=tuple(10 * C[:2] / np.linalg.norm(C[:2])), color=TEXT_2, fontsize=9)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Camera trajectory, top view (arrows: optical axis $z_c$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    save(fig, path)


_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
 body{margin:0;font:13px system-ui,sans-serif;background:#fff;color:#191919}
 header{padding:8px 12px;border-bottom:1px solid #ddd}
 header small{color:#666}
 canvas{display:block;width:100vw;height:calc(100vh - 52px);cursor:grab}
 .key span{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px;vertical-align:-1px}
</style></head><body>
<header><b>__TITLE__</b> <span class="key"><span style="background:#257de0"></span>GT points
<span style="background:#f47230"></span>cameras (thick edge = image top)</span><br>
<small>Drag to rotate, wheel to zoom. World frame in metres, Z up. Synthetic geometric data, no occlusion.</small></header>
<canvas id="c"></canvas>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), g = cv.getContext('2d');
let yaw = -0.9, pitch = 0.45, zoom = 1, drag = null;
function resize(){ cv.width = cv.clientWidth*devicePixelRatio; cv.height = cv.clientHeight*devicePixelRatio; draw(); }
function proj(p){ // orbit view around the data centre, perspective
  const x=p[0]-D.mid[0], y=p[1]-D.mid[1], z=p[2]-D.mid[2];
  const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const x1=cy*x+sy*y, y1=-sy*x+cy*y;            // yaw about Z
  const d = y1*cp + z*sp, up = -y1*sp + z*cp;   // pitch
  const dist = D.radius*3, f = Math.min(cv.width,cv.height)*0.9*zoom/ (2*D.radius) * dist;
  const s = f/(dist + d);
  return [cv.width/2 + x1*s, cv.height/2 - up*s, d];
}
function line(a,b,w){ const p=proj(a), q=proj(b); g.lineWidth=w*devicePixelRatio; g.beginPath(); g.moveTo(p[0],p[1]); g.lineTo(q[0],q[1]); g.stroke(); }
function draw(){
  g.clearRect(0,0,cv.width,cv.height);
  const pts = D.points.map(proj).sort((a,b)=>b[2]-a[2]);
  g.fillStyle='#257de0';
  for(const p of pts){ g.beginPath(); g.arc(p[0],p[1],2*devicePixelRatio,0,7); g.fill(); }
  g.strokeStyle='#f47230';
  for(const c of D.cameras){
    for(const k of c.F){ line(c.C,k,1); }
    for(let k=0;k<4;k++) line(c.F[k], c.F[(k+1)%4], k==0?3:1);
    const p=proj(c.C); g.fillStyle='#666'; g.font=(11*devicePixelRatio)+'px system-ui'; g.fillText(c.id,p[0]+4,p[1]-4);
  }
}
cv.onmousedown=e=>{drag=[e.clientX,e.clientY]; cv.style.cursor='grabbing'};
window.onmouseup=()=>{drag=null; cv.style.cursor='grab'};
window.onmousemove=e=>{ if(!drag) return; yaw+= (e.clientX-drag[0])*0.008; pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*0.008)); drag=[e.clientX,e.clientY]; draw(); };
cv.onwheel=e=>{ e.preventDefault(); zoom*=Math.exp(-e.deltaY*0.001); draw(); };
window.onresize=resize; resize();
</script></body></html>
"""


def write_html_viewer(ds: MultiViewDataset, path, frustum_depth_m: float = 0.6, title: str | None = None) -> None:
    """Self-contained HTML/Canvas point-cloud viewer (no JS libraries, no network)."""
    cams = [{"id": c.camera_id, "C": np.round(c.center_w, 5).tolist(),
             "F": np.round(frustum_corners_w(c, frustum_depth_m), 5).tolist()} for c in ds.cameras]
    allp = np.vstack([ds.points3d] + [np.array([c["C"]] + c["F"]) for c in cams])
    lo, hi = allp.min(0), allp.max(0)
    data = {"points": np.round(ds.points3d, 5).tolist(), "cameras": cams,
            "mid": ((lo + hi) / 2).tolist(), "radius": float(np.linalg.norm(hi - lo) / 2)}
    name = title or f"{ds.metadata.get('dataset_name', 'dataset')} - synthetic point cloud viewer"
    html = _HTML.replace("__TITLE__", name).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
