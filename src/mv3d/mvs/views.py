"""Source-view selection for multi-view stereo.

For a reference camera, candidate views are ranked by the triangulation angle they form
with it at a scene point (e.g. the centroid of the sparse SfM points). Views below
``min_deg`` give a weak depth constraint and views above ``max_deg`` see too different an
appearance; the ``k`` smallest angles inside that band are kept.
"""

from __future__ import annotations

import numpy as np

from mv3d.camera.pinhole import PinholeCamera


def triangulation_angle_deg(c1: np.ndarray, c2: np.ndarray, X: np.ndarray) -> float:
    a, b = c1 - X, c2 - X
    cosang = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))


def select_sources(cams: list[PinholeCamera], ref: int, center: np.ndarray, k: int, min_deg: float = 3.0,
                   max_deg: float = 60.0) -> list[int]:
    ang = [(triangulation_angle_deg(cams[ref].center, c.center, center), j) for j, c in enumerate(cams) if j != ref]
    ok = sorted((a, j) for a, j in ang if min_deg <= a <= max_deg)
    return [j for _, j in ok[: int(k)]]
