"""Make the Phase 6 figures from saved experiment outputs; copy them to ``docs/figures/phase6``.

Inputs (all produced by the Phase 6 experiments; a missing input skips its figure):
  outputs/experiments/phase6/matching/summary_{matching,sfm}.json
  outputs/experiments/phase6/stereo/{summary.json,examples.npz,rows/}
  outputs/training/<run>/history.json
  outputs/experiments/phase6/reconstruction/{summary.json,examples.npz}
  outputs/experiments/phase5/results.csv (Phase 5 PatchMatch fusion on the same scenes)
Two figures run a network again (``--gpu``): the matching example (one pair, 45 deg) and the
failure cases (largest-error test pairs, re-predicted with the stored checkpoint).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from mv3d.core.config import load_config  # noqa: E402
from mv3d.datasets.stereo_synthetic import load_sample  # noqa: E402
from mv3d.visualization import phase6 as V  # noqa: E402

P6 = REPO_ROOT / "outputs" / "experiments" / "phase6"
OUT = REPO_ROOT / "outputs" / "figures" / "phase6"
DOCS = REPO_ROOT / "docs" / "figures" / "phase6"


def _json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def phase5_fusion():
    p = REPO_ROOT / "outputs" / "experiments" / "phase5" / "results.csv"
    if not p.exists():
        return {}
    acc = defaultdict(list)
    for r in csv.DictReader(open(p)):
        if r["study"] == "fusion" and r["group"] == "min_consistent=2" and r["variant"].startswith("pm_init_sweep"):
            acc[(r["variant"], r["metric"])].append(float(r["value"]))
    out = {}
    for (v, m), x in acc.items():
        lab = "Phase 5 PatchMatch, " + ("true poses" if v.endswith("ground_truth") else "SfM poses")
        out.setdefault(lab, {})[m] = float(np.median(x))
    return out


def stereo_rows():
    rows = []
    for f in sorted((P6 / "stereo" / "rows").glob("*.csv")):
        rows += list(csv.DictReader(open(f)))
    return rows


def match_example(cfg, p6):
    from phase3_images import render  # noqa: PLC0415
    from phase6_matching import Method  # noqa: PLC0415

    from mv3d.evaluation.correspondence import match_residuals  # noqa: PLC0415

    s = p6["matching"]
    scene, cams = render(cfg, int(s["trial_seed_base"]))
    i, j = 0, 2  # 45 deg on the first ring
    res = {}
    for name in ("sift", "superpoint_lightglue", "sift_lightglue"):
        M = Method(s["methods"][name], cfg["phase3"], int(s["max_keypoints"]))
        fi, fj = M.extract(scene.views[i].image), M.extract(scene.views[j].image)
        m = M.match(fi, fj)
        ua, ub = fi.uv[m[:, 0]], fj.uv[m[:, 1]]
        r, vis = match_residuals(scene.faces, cams[i], cams[j], ua, ub)
        ok = vis & (np.linalg.norm(np.nan_to_num(r, nan=np.inf), axis=1) <= float(s["correct_threshold_px"]))
        res[name] = (ua, ub, ok)
    return V.match_example_figure(scene.views[i].image, scene.views[j].image, res, OUT,
                                  "Putative matches, views 0 and 2 of scene 3000 (45 deg); correct = within 2 px of "
                                  "the exact transfer")


def stereo_examples(p6):
    ex = P6 / "stereo" / "examples.npz"
    if not ex.exists():
        return None
    z = np.load(ex)
    root = REPO_ROOT / p6["stereo"]["dataset"]
    want = ["sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow", "raft_ft_full", "tiny_scratch"]
    files = ["test/s800000_r0.npz", "test/s800001_r0.npz", "test_texture/s820000_r0.npz"]
    pairs = []
    for f in files:
        maps = {m: z[f"{m}::{f}"].astype(np.float32) for m in want if f"{m}::{f}" in z}
        if not maps:
            continue
        s = load_sample(root / f)
        g = np.where(s.valid, s.disparity, np.nan)
        pairs.append({"left": s.left, "gt": g, "name": f, "maps": maps,
                      "texture_class": np.where(s.texture_class >= 0, s.texture_class, np.nan)})
    common = set.intersection(*(set(p["maps"]) for p in pairs)) if pairs else set()
    for p in pairs:
        p["maps"] = {m: p["maps"][m] for m in want if m in common}
    return V.stereo_examples_figure(pairs, OUT) if pairs else None


def failure_cases(p6, rows, k=3):
    import torch  # noqa: PLC0415

    from phase6_stereo import load_model  # noqa: PLC0415

    models = load_config(REPO_ROOT / "configs" / "neural_stereo.yaml")
    worst = defaultdict(dict)
    for r in rows:
        if r["study"] == "accuracy" and r["metric"] == "epe" and r["group"].endswith("|all"):
            worst[r["variant"]][(r["group"].split("|")[0], int(r["trial"]))] = float(r["value"])
    root = REPO_ROOT / p6["stereo"]["dataset"]
    man = json.loads((root / "manifest.json").read_text())
    by_split = defaultdict(list)
    for e in man["pairs"]:
        by_split[e["split"]].append(e)
    cases = []
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for method in ("raft_ft_full", "raft_sceneflow"):
        if method not in worst:
            continue
        cand = sorted(((v, key) for key, v in worst[method].items() if key[0] != "val"), reverse=True)[:k]
        pred = load_model(method, models, dev)
        for v, (split, i) in cand:
            e = by_split[split][i]
            s = load_sample(root / e["file"])
            d = pred.predict(s.left, s.right)
            g = np.where(s.valid, s.disparity, np.nan)
            cases.append({"left": s.left, "gt": g, "pred": d, "method": V._l(method),
                          "title": f"{e['file']} (max GT disparity {np.nanmax(g):.0f} px)",
                          "caption": f"EPE {v:.2f} px (non-occluded)"})
        del pred
    return V.failure_figure(cases, OUT) if cases else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="also make the figures that re-run a network")
    args = ap.parse_args(argv)
    cfg = load_config(REPO_ROOT / "configs" / "phase6.yaml")
    p6 = cfg["phase6"]
    made = []
    mt, sf = _json(P6 / "matching" / "summary_matching.json"), _json(P6 / "matching" / "summary_sfm.json")
    if mt and sf:
        made.append(V.matching_figure(mt["matching"], sf["sfm"], OUT))
    st = _json(P6 / "stereo" / "summary.json") or {}
    acc, mb, rob, tm = (st.get(k, {}) for k in ("accuracy", "middlebury", "robustness", "timing"))
    rows = stereo_rows()
    if acc:
        meth = [m for m in ["bm_zncc", "sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow",
                            "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch"] if m in acc]
        made.append(V.regions_figure(acc, meth, OUT))
        ft = [m for m in ["raft_sceneflow", "raft_middlebury", "raft_ft_frozen_encoder", "raft_ft_full",
                          "tiny_scratch", "sgm_census"] if m in acc]
        made.append(V.finetune_figure(acc, mb, ft, OUT))
        made.append(stereo_examples(p6))
    hist = {r: _json(REPO_ROOT / "outputs" / "training" / r / "history.json")
            for r in ("raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch")}
    hist = {k: v for k, v in hist.items() if v}
    if hist:
        made.append(V.training_figure(hist, OUT))
    if rob:
        rb = p6["stereo"]["robustness"]
        kinds = {k: [float(x) for x in v] for k, v in rb["degradations"].items()}
        kinds["baseline"] = [float(x) for x in rb["baselines_m"]]
        made.append(V.robustness_figure(rob, [m for m in rb["methods"] if m in rob], kinds, OUT))
    if tm and acc:
        pts = []
        for key, g in tm.items():
            m = key.split("@")[0]
            e = acc.get(m, {}).get("test|all", {}).get("bad3_incl_missing", {}).get("mean")
            if e is not None and "latency_median_s" in g["all"]:
                pts.append((key, g["all"]["latency_median_s"]["mean"], e))
        made.append(V.pareto_figure(pts, OUT, "Accuracy vs latency (RTX 5070 Laptop GPU / i7-13650HX CPU)"))
        mem = [(f"{k.split('@')[0]} inference", g["all"]["gpu_peak_mb"]["mean"]) for k, g in tm.items()
               if "gpu_peak_mb" in g["all"]]
        for r, h in hist.items():
            peaks = [x.get("gpu_peak_mb") for x in h["history"]["train"] if x.get("gpu_peak_mb")]
            if peaks:
                mem.append((f"{r} training", max(peaks)))
        made.append(V.memory_figure(mem, OUT))
    rec = _json(P6 / "reconstruction" / "summary.json")
    rz = P6 / "reconstruction" / "examples.npz"
    if rec and rz.exists():
        z = np.load(rz)
        ex = defaultdict(dict)
        for k in z.files:
            a, b = k.split("::")
            ex[a][b] = z[k]
        made += V.reconstruction_figure(rec, ex, phase5_fusion(), OUT)
    if args.gpu:
        made.append(match_example(cfg, p6))
        if rows:
            made.append(failure_cases(p6, rows))
    DOCS.mkdir(parents=True, exist_ok=True)
    for p in [m for m in made if m]:
        if p.stat().st_size > 1_000_000:  # image-heavy figures: smaller copy for the repository
            from PIL import Image  # noqa: PLC0415

            im = Image.open(p)
            im.resize((int(im.width * 0.6), int(im.height * 0.6)), Image.LANCZOS).save(DOCS / p.name, optimize=True)
        else:
            shutil.copy2(p, DOCS / p.name)
        print("  ", p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
