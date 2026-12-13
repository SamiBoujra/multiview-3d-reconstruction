"""Phase 1 runtime benchmark: camera model and geometric solvers, ours vs OpenCV.

All timings are CPU wall clock (time.perf_counter), warm-up + repeats, on fixed
seeded inputs from the default synthetic dataset (sigma = 0.5 px). OpenCV is
compiled C++; ours is vectorised NumPy (plus Python loops in LM/RANSAC), so the
comparison measures implementation cost, not algorithmic complexity alone.

Usage (from the repository root):
    python benchmarks/benchmark_geometry.py
    python benchmarks/benchmark_geometry.py --repeats 5 --warmup 1
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

from mv3d.camera.distortion import BrownConrady  # noqa: E402
from mv3d.camera.pinhole import PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.synthetic import generate_synthetic_dataset  # noqa: E402
from mv3d.datasets.tracks import dense_tracks  # noqa: E402
from mv3d.evaluation.system_info import collect_system_info  # noqa: E402
from mv3d.evaluation.timing import benchmark, write_results  # noqa: E402
from mv3d.geometry.epipolar import estimate_relative_pose, fundamental_8point  # noqa: E402
from mv3d.geometry.pnp import solve_pnp, solve_pnp_ransac  # noqa: E402
from mv3d.geometry.triangulation import triangulate  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out-dir", default="outputs/benchmarks/phase1")
    args = ap.parse_args(argv)

    cfg = load_config(REPO_ROOT / "configs" / "synthetic.yaml")
    cfg["dataset"]["noise"]["sigma_px"] = 0.5
    ds = generate_synthetic_dataset(cfg)
    cams = [PinholeCamera.from_dataset_camera(c) for c in ds.cameras]
    tr = dense_tracks(ds)
    cfg_o = copy.deepcopy(cfg)
    cfg_o["dataset"]["outliers"]["fraction"] = 0.2
    ds_o = generate_synthetic_dataset(cfg_o)
    tr_o = dense_tracks(ds_o)

    results = []

    def run(fn, name, **params):
        results.append(benchmark(fn, name, repeats=args.repeats, warmup=args.warmup, params=params))

    # Camera model --------------------------------------------------------------
    X = stream_rng(0, "bench").uniform(-1, 1, (100_000, 3))
    cam, K = cams[0], cams[0].intrinsics.K
    rvec = cv2.Rodrigues(cam.R_cw)[0]
    d = BrownConrady(-0.25, 0.08, 1e-3, -2e-3, -0.01)
    camd = PinholeCamera(cam.intrinsics, cam.R_cw, cam.t_cw, d)
    run(lambda: cam.project(X), "project", impl="ours", n=100_000, distortion=False)
    run(lambda: cv2.projectPoints(X, rvec, cam.t_cw, K, None), "project", impl="cv2", n=100_000, distortion=False)
    run(lambda: camd.project(X), "project", impl="ours", n=100_000, distortion=True)
    run(lambda: cv2.projectPoints(X, rvec, cam.t_cw, K, d.as_array()), "project", impl="cv2", n=100_000,
        distortion=True)
    run(lambda: cam.project_with_jacobians(X[:10_000]), "project_with_jacobians", impl="ours", n=10_000)
    run(lambda: cv2.projectPoints(X[:10_000], rvec, cam.t_cw, K, None), "projectPoints_with_jacobian",
        impl="cv2", n=10_000)  # cv2 always returns its 2Nx(10+k) Jacobian
    uvd = camd.project(X).uv
    run(lambda: camd.normalized(uvd), "undistort", impl="ours", n=100_000)
    run(lambda: cv2.undistortPoints(uvd.reshape(-1, 1, 2), K, d.as_array()), "undistort", impl="cv2",
        n=100_000, note="cv2 default: 5 fixed-point iterations (less accurate)")

    # Triangulation (8 views, 500 points) ---------------------------------------
    for method in ("dlt", "midpoint", "dlt+lm"):
        run(lambda m=method: triangulate(cams, tr.uv, tr.mask, m), "triangulate", impl="ours", method=method,
            points=500, views=8)
    m01 = tr.mask[:, 0] & tr.mask[:, 1]
    P0, P1 = cams[0].projection_matrix, cams[1].projection_matrix
    u0, u1 = tr.uv[m01, 0].T.copy(), tr.uv[m01, 1].T.copy()
    mask2 = np.zeros_like(tr.mask)
    mask2[m01, 0] = mask2[m01, 1] = True
    run(lambda: triangulate(cams, tr.uv, mask2, "dlt"), "triangulate_two_view", impl="ours", points=int(m01.sum()))
    run(lambda: cv2.triangulatePoints(P0, P1, u0, u1), "triangulate_two_view", impl="cv2", points=int(m01.sum()))

    # PnP -----------------------------------------------------------------------
    m = tr.mask[:, 3]
    Xp, up = ds.points3d[m], tr.uv[m, 3]
    run(lambda: solve_pnp(cams[3], Xp, up, refine=False), "pnp", impl="ours", method="dlt", points=int(m.sum()))
    run(lambda: solve_pnp(cams[3], Xp, up), "pnp", impl="ours", method="dlt+lm", points=int(m.sum()))
    run(lambda: cv2.solvePnP(Xp, up, K, None, flags=cv2.SOLVEPNP_ITERATIVE), "pnp", impl="cv2",
        method="iterative", points=int(m.sum()))
    run(lambda: cv2.solvePnP(Xp, up, K, None, flags=cv2.SOLVEPNP_SQPNP), "pnp", impl="cv2", method="sqpnp",
        points=int(m.sum()))
    mo = tr_o.mask[:, 3]
    Xo, uo = ds_o.points3d[mo], tr_o.uv[mo, 3]
    run(lambda: solve_pnp_ransac(cams[3], Xo, uo, 2.0, stream_rng(0, "b")), "pnp_ransac_20pct_outliers",
        impl="ours", points=int(mo.sum()))

    def cv_pnp_ransac():
        cv2.setRNGSeed(0)
        return cv2.solvePnPRansac(Xo, uo, K, None, reprojectionError=2.0, confidence=0.999)

    run(cv_pnp_ransac, "pnp_ransac_20pct_outliers", impl="cv2", points=int(mo.sum()))

    # Two-view ------------------------------------------------------------------
    x1, _ = cams[0].normalized(tr.uv[m01, 0])
    x2, _ = cams[1].normalized(tr.uv[m01, 1])
    run(lambda: fundamental_8point(tr.uv[m01, 0], tr.uv[m01, 1]), "fundamental_8point", impl="ours",
        points=int(m01.sum()))
    run(lambda: cv2.findFundamentalMat(u0.T, u1.T, cv2.FM_8POINT), "fundamental_8point", impl="cv2",
        points=int(m01.sum()))
    run(lambda: estimate_relative_pose(x1, x2, robust=False), "relative_pose_8pt+lm", impl="ours",
        points=int(m01.sum()))
    mo01 = tr_o.mask[:, 0] & tr_o.mask[:, 1]
    y1, _ = cams[0].normalized(tr_o.uv[mo01, 0])
    y2, _ = cams[1].normalized(tr_o.uv[mo01, 1])
    run(lambda: estimate_relative_pose(y1, y2, threshold=2 / 800, rng=stream_rng(0, "e")),
        "relative_pose_ransac_20pct_outliers", impl="ours", points=int(mo01.sum()))

    def cv_e():
        cv2.setRNGSeed(0)
        E, msk = cv2.findEssentialMat(y1, y2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=2 / 800)
        return cv2.recoverPose(E[:3], y1, y2, np.eye(3), mask=msk)

    run(cv_e, "relative_pose_ransac_20pct_outliers", impl="cv2", method="5pt", points=int(mo01.sum()))

    out = Path(args.out_dir)
    out = out if out.is_absolute() else REPO_ROOT / out
    write_results(results, out / "benchmark_phase1.json", out / "benchmark_phase1.csv",
                  extra={"description": "Phase 1 geometry benchmark (CPU)", "opencv_version": cv2.__version__,
                         "system": collect_system_info(REPO_ROOT)})
    print(f"{'benchmark':<38} {'params':<52} {'median ms':>10} {'p95 ms':>9}")
    for r in results:
        params = ", ".join(f"{k}={v}" for k, v in r.params.items() if k != "note")
        print(f"{r.name:<38} {params:<52} {r.median_s * 1e3:>10.3f} {r.p95_s * 1e3:>9.3f}")
    print(f"Wrote {out / 'benchmark_phase1.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
