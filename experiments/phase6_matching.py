"""Phase 6, research question 1: learned features and matching against SIFT / ORB.

Same rendered scenes, image pairs and exact ground truth as the Phase 3 matching study
(``configs/phase6.yaml``, section ``phase6.matching``):

1. matching - per viewpoint group (22.5 / 45 / 67.5 / 90 deg on a ring, and across
   rings): keypoints, putative matches, precision (exact transfer within 2 px), recall
   (correct matches / ground-truth correspondences between the two keypoint sets),
   verification inlier ratio and precision (this package's MAGSAC essential-matrix
   verification), localisation residuals of correct verified matches, timings;
2. sfm - the full Phase 3 pipeline with each extractor/matcher plugged in
   (:func:`mv3d.sfm.pipeline.run_image_sfm` hooks): registration, pose and point errors
   after Sim(3) alignment, track length and correctness (Phase 3 ``evaluate``).

A ground-truth correspondence for keypoint ``a`` of image i: its exact transfer into j
is visible and the nearest keypoint ``b`` of j lies within the threshold, with ``a`` also
the keypoint of i whose transfer is nearest to ``b`` (mutual).

GPU timings may be disturbed by other GPU work (the training runs share the GPU);
latency is measured separately in ``experiments/phase6_stereo.py --only timing``.

Usage (repository root):
    python experiments/phase6_matching.py [--quick] [--only matching|sfm]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from mv3d.core.config import load_config  # noqa: E402
from mv3d.core.rng import stream_rng  # noqa: E402
from mv3d.datasets.rendered import transfer  # noqa: E402
from mv3d.evaluation.correspondence import match_residuals  # noqa: E402
from mv3d.features.detection import detect  # noqa: E402
from mv3d.matching.pairwise import match_descriptors, verify_pair  # noqa: E402
from mv3d.sfm.pipeline import run_image_sfm  # noqa: E402
from phase3_images import evaluate, render, study_pairs  # noqa: E402

FIELDS = ["study", "variant", "metric", "value", "group", "trial", "seed"]


def add(rows, base, variant, metrics, group=""):
    for k, v in metrics.items():
        if v is None:
            continue
        rows.append(base | {"variant": variant, "metric": k, "value": float(v), "group": group})


class Method:
    """Extractor + matcher of one configuration, with per-call timing."""

    def __init__(self, spec, p3, max_kp):
        self.ext_kind, self.match_kind = spec["extractor"], spec["matcher"]
        self.fo = dict(p3["pipeline"]["features"])
        self.mo = p3["pipeline"]["matching"]
        self.t_ext, self.t_match = [], []
        self.lg = None
        if self.ext_kind in ("sift_lg", "sift_lg_c", "superpoint"):
            from mv3d.neural.features.lightglue import Extractor, Matcher

            kind = "superpoint" if self.ext_kind == "superpoint" else "sift"
            self.extractor = Extractor(kind, max_kp, correct_offset=self.ext_kind == "sift_lg_c")
            self.lg = Matcher(kind)
        self.max_kp = max_kp
        self.device = "cuda" if self.lg is not None and self.lg.device.type == "cuda" else "cpu"

    def extract(self, img):
        t = time.perf_counter()
        if self.ext_kind in ("sift", "orb"):
            f = detect(img, self.ext_kind, self.fo["max_features"], True, self.fo["contrast_threshold"])
        else:
            f = self.extractor(img)
        self.t_ext.append(time.perf_counter() - t)
        return f

    def match(self, f1, f2):
        t = time.perf_counter()
        if self.match_kind == "ratio":
            m = match_descriptors(f1, f2, self.mo["ratio"], self.mo["mutual"])
        else:
            m = self.lg(f1, f2)[0]
        self.t_match.append(time.perf_counter() - t)
        return m


def gt_correspondences(faces, ci, cj, uv_i, uv_j, thr):
    """Number of mutual nearest keypoint pairs within ``thr`` after exact transfer."""
    if len(uv_i) == 0 or len(uv_j) == 0:
        return 0
    t, vis = transfer(faces, ci, cj, uv_i)
    idx = np.flatnonzero(vis)
    if idx.size == 0:
        return 0
    tree_j = cKDTree(uv_j)
    d, nn = tree_j.query(t[idx], distance_upper_bound=thr)
    ok = np.isfinite(d)
    a, b = idx[ok], nn[ok]
    tree_t = cKDTree(t[idx])
    _, back = tree_t.query(uv_j[b])
    return int(np.sum(idx[back] == a))


def matching_study(cfg, p6, rows, quick):
    s = p6["matching"]
    p3 = cfg["phase3"]
    thr = float(s["correct_threshold_px"])
    mo = p3["pipeline"]["matching"]
    n_ring = int(cfg["dataset"]["trajectory"]["rings"][0][0])
    groups = study_pairs(n_ring, s["separations"], s["cross_ring"])
    trials = 1 if quick else int(s["trials"])
    methods = {k: Method(v, p3, int(s["max_keypoints"])) for k, v in s["methods"].items()}
    for k in range(trials):
        seed = int(s["trial_seed_base"]) + k
        scene, cams = render(cfg, seed)
        base = {"study": "matching", "trial": k, "seed": seed}
        for name, M in methods.items():
            M.t_ext, M.t_match = [], []
            feats = [M.extract(v.image) for v in scene.views]
            add(rows, base, name, {"keypoints_per_image": np.mean([len(f) for f in feats]),
                                   "extract_ms_per_image": 1e3 * np.median(M.t_ext)}, "all")
            for gname, pairs in (groups[:2] if quick else groups):
                agg = defaultdict(list)
                resid = []
                rng = stream_rng(seed, f"p6_matching_{name}_{gname}")
                for i, j in pairs:
                    m = M.match(feats[i], feats[j])
                    r, vis = match_residuals(scene.faces, cams[i], cams[j], feats[i].uv[m[:, 0]], feats[j].uv[m[:, 1]])
                    ok = vis & (np.linalg.norm(np.nan_to_num(r, nan=np.inf), axis=1) <= thr)
                    vp = verify_pair(feats[i], feats[j], cams[i].intrinsics, cams[j].intrinsics, m, i, j,
                                     mo["threshold_px"], rng, mo["solver"], mo["min_inliers"], mo["confidence"],
                                     mo["max_iterations"])
                    agg["putative"].append(len(m))
                    agg["correct"].append(int(ok.sum()))
                    agg["gt"].append(gt_correspondences(scene.faces, cams[i], cams[j], feats[i].uv, feats[j].uv, thr))
                    agg["verified"].append(int(vp.inliers.sum()))
                    agg["verified_correct"].append(int((vp.inliers & ok).sum()))
                    agg["pair_verified"].append(vp.R is not None)
                    resid.append(r[vp.inliers & ok])
                put, cor, gt = (np.sum(agg[x]) for x in ("putative", "correct", "gt"))
                ver, verc = np.sum(agg["verified"]), np.sum(agg["verified_correct"])
                met = {"putative_per_pair": put / len(pairs), "correct_per_pair": cor / len(pairs),
                       "precision": cor / max(put, 1), "recall": cor / max(gt, 1),
                       "gt_correspondences_per_pair": gt / len(pairs),
                       "inlier_ratio": ver / max(put, 1), "verified_per_pair": ver / len(pairs),
                       "verified_precision": verc / max(ver, 1), "verified_correct_per_pair": verc / len(pairs),
                       "pairs_verified_fraction": float(np.mean(agg["pair_verified"])),
                       "match_ms_per_pair": 1e3 * float(np.median(M.t_match[-len(pairs):]))}
                R = np.concatenate(resid) if resid else np.zeros((0, 2))
                if R.shape[0]:
                    met |= {"residual_mean_u_px": R[:, 0].mean(), "residual_mean_v_px": R[:, 1].mean(),
                            "residual_rms_px": float(np.sqrt(np.mean(np.sum(R ** 2, 1)))),
                            "residual_median_norm_px": float(np.median(np.linalg.norm(R, axis=1))),
                            "residual_count": R.shape[0]}
                add(rows, base, name, met, gname)
            print(f"  matching trial {k} {name}: done", flush=True)
        add(rows, base, "device", {"lightglue_on_cuda": float(any(M.device == "cuda" for M in methods.values()))})


def sfm_study(cfg, p6, rows, quick):
    s = p6["matching"]
    p3 = cfg["phase3"]
    trials = 1 if quick else int(s["trials"])
    names = s["sfm_methods"][: (2 if quick else None)]
    methods = {k: Method(s["methods"][k], p3, int(s["max_keypoints"])) for k in names}
    for k in range(trials):
        seed = int(s["trial_seed_base"]) + k
        scene, cams = render(cfg, seed)
        base = {"study": "sfm", "trial": k, "seed": seed}
        for name, M in methods.items():
            rng = stream_rng(seed, "pipeline")
            res = run_image_sfm([v.image for v in scene.views], [c.intrinsics for c in cams], rng,
                                p3["pipeline"], extractor=M.extract, matcher=M.match)
            out, _ = evaluate(scene, cams, res, float(p3["correct_threshold_px"]), float(p3["gross_error_m"]))
            lengths = res.tracks.mask.sum(1)
            valid = res.reconstruction.valid_points
            out |= {"track_length_mean": float(lengths.mean()) if lengths.size else 0.0,
                    "reconstructed_track_length_mean": float(lengths[valid].mean()) if valid.any() else 0.0}
            add(rows, base, name, out)
            print(f"  sfm trial {k} {name}: registered {out['registered_fraction']:.2f} "
                  f"rot {out.get('rotation_err_deg_median', float('nan')):.3f} deg "
                  f"centre {1e3 * out.get('center_err_m_median', float('nan')):.2f} mm "
                  f"({res.timings_s['total']:.0f} s)", flush=True)


def summarize(rows):
    acc = defaultdict(list)
    for r in rows:
        acc[(r["study"], r["variant"], r["group"], r["metric"])].append(r["value"])
    out: dict = {}
    for (st, v, g, m), vals in acc.items():
        out.setdefault(st, {}).setdefault(v, {}).setdefault(g or "all", {})[m] = {
            "median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "phase6.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["matching", "sfm"], action="append")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    p6 = cfg["phase6"]
    out = Path(args.out_dir) if args.out_dir else REPO_ROOT / p6["output_dir"] / "matching"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t = time.perf_counter()
    for st in args.only or ["matching", "sfm"]:
        print(f"[{st}]", flush=True)
        (matching_study if st == "matching" else sfm_study)(cfg, p6, rows, args.quick)
        sel = [r for r in rows if r["study"] == st]
        with open(out / f"results_{st}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sel)
        (out / f"summary_{st}.json").write_text(json.dumps(summarize(sel), indent=1))
    print(f"{len(rows)} rows in {time.perf_counter() - t:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
