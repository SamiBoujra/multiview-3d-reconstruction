"""Phase 6 stereo experiments A-E: classical vs learned disparity on identical rectified pairs.

Configuration: ``configs/phase6.yaml`` (section ``phase6.stereo``) and
``configs/neural_stereo.yaml`` (models). Every method receives the same grey uint8 pair
(networks: replicated to three channels) and is scored on the same masks.

Studies (``--only``):

* ``accuracy`` (A, B, C) - all pairs of the val / test / test_geometry / test_texture
  splits; PatchMatch on the first ``patchmatch_pairs`` test pairs. Per pair and region:
  coverage (fraction of the region with an estimate), EPE / median / RMSE / bad-1/2/3 of
  the estimates, bad-3 counting missing estimates as bad, depth MAE / RMSE / AbsRel.
  Regions: all non-occluded pixels; texture classes (textured, weak, uniform, repeated);
  depth discontinuities (band of ``discontinuity_px`` around relative jumps > 5 %);
  slanted surfaces (ray-normal angle > ``slant_deg``); occluded pixels (scored against
  the true disparity of the occluded surface; no method can match them);
* ``middlebury`` (B) - MiddEval3 training pairs, quarter resolution, grey, non-occluded
  mask (mask0nocc == 255); classical search range ``[0, ndisp]`` from calib.txt;
* ``robustness`` (D) - degradations of :mod:`mv3d.datasets.degradations` and re-rendered
  baselines on a subset of test pairs;
* ``timing`` (E) - latency (median, p95; warm-up; CUDA-synchronised), peak GPU memory,
  process RSS, parameter count and checkpoint size, on GPU and CPU, run alone.

Rows are stored per (study, method) in ``<out>/rows/``; finished methods are skipped
unless ``--force``, so classical methods can run while networks are still training.

Usage (repository root):
    python experiments/phase6_stereo.py --only accuracy --methods classical
    python experiments/phase6_stereo.py --only accuracy --methods learned
    python experiments/phase6_stereo.py --only middlebury | robustness | timing
    python experiments/phase6_stereo.py --summarize
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from mv3d.camera.pinhole import Intrinsics, PinholeCamera  # noqa: E402
from mv3d.core.config import load_config  # noqa: E402
from mv3d.datasets import degradations  # noqa: E402
from mv3d.datasets.stereo_synthetic import TEXTURE_CLASSES, build_faces, load_sample, render_pair  # noqa: E402

FIELDS = ["study", "variant", "metric", "value", "group", "trial", "seed"]
CLASSICAL = ("bm_zncc", "sgm_census", "sgm_zncc", "opencv_sgbm")


# --------------------------------------------------------------------------- regions and metrics
def left_camera(meta, shape):
    h, w = shape
    f = meta["focal_px"]
    K = Intrinsics(f, f, (w - 1) / 2, (h - 1) / 2, w, h)
    return PinholeCamera(K, np.asarray(meta["R_cw"]), np.asarray(meta["t_cw"]))


def regions(s, scene_spec, disc_px, slant_deg):
    v = s.valid
    reg = {"all": v}
    for i, n in enumerate(TEXTURE_CLASSES):
        reg[n] = v & (s.texture_class == i)
    z = np.where(np.isfinite(s.depth), s.depth, 1e3).astype(np.float64)
    jump = np.zeros(z.shape, bool)
    rx = np.abs(np.diff(z, axis=1)) / np.minimum(z[:, 1:], z[:, :-1]) > 0.05
    ry = np.abs(np.diff(z, axis=0)) / np.minimum(z[1:], z[:-1]) > 0.05
    jump[:, 1:] |= rx
    jump[:, :-1] |= rx
    jump[1:] |= ry
    jump[:-1] |= ry
    k = 2 * int(disc_px) + 1
    reg["discontinuity"] = v & (cv2.dilate(jump.astype(np.uint8), np.ones((k, k), np.uint8)) > 0)
    if scene_spec is not None:
        faces, _ = build_faces(scene_spec)
        cam = left_camera(s.meta, s.left.shape)
        h, w = s.left.shape
        vv, uu = np.mgrid[0:h, 0:w]
        rays = np.stack([uu, vv, np.ones_like(uu)], -1).astype(np.float64) @ cam.intrinsics.K_inv.T
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        nrm = np.zeros((h, w, 3))
        for i, f in enumerate(faces):
            nrm[s.face_id == i] = cam.R_cw @ f.normal
        slant = np.degrees(np.arccos(np.clip(np.abs((rays * nrm).sum(-1)), 0, 1)))
        reg["slanted"] = v & (slant > slant_deg)
    reg["occluded"] = s.occluded
    return reg


def disparity_metrics(d, g, mask, depth_fn=None):
    n = int(mask.sum())
    if n == 0:
        return {}
    est = mask & np.isfinite(d)
    out = {"pixels": n, "coverage": est.sum() / n}
    if est.any():
        e = d[est] - g[est]
        ae = np.abs(e)
        out |= {"epe": ae.mean(), "median_err": np.median(ae), "rmse": np.sqrt(np.mean(e ** 2)),
                "bad1": (ae > 1).mean(), "bad2": (ae > 2).mean(), "bad3": (ae > 3).mean()}
        out["bad3_incl_missing"] = ((ae > 3).sum() + (n - est.sum())) / n
        if depth_fn is not None:
            zd, zg = depth_fn(d[est]), depth_fn(g[est])
            ok = np.isfinite(zd) & (zd > 0)
            if ok.any():
                ez = zd[ok] - zg[ok]
                out |= {"depth_mae_m": np.abs(ez).mean(), "depth_rmse_m": np.sqrt(np.mean(ez ** 2)),
                        "depth_absrel": np.mean(np.abs(ez) / zg[ok]), "depth_positive_fraction": ok.mean()}
    return out


def score(d, s, reg):
    fB = s.meta["focal_px"] * s.meta["baseline_m"]

    def depth(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, fB / x, np.nan)

    return {r: disparity_metrics(d, s.disparity, m, depth) for r, m in reg.items()}


def rows_for(study, method, split, pair_idx, seed, res, extra=None):
    out = []
    for r, met in res.items():
        for k, v in (met | (extra or {})).items():
            if v is None or not np.isfinite(v):
                continue
            out.append({"study": study, "variant": method, "metric": k, "value": float(v),
                        "group": f"{split}|{r}", "trial": pair_idx, "seed": seed})
    return out


# --------------------------------------------------------------------------- methods
def run_classical(name, L, R, d_min, nd, lr_check):
    from phase4_dense import run_method

    p4 = load_config(REPO_ROOT / "configs" / "phase4.yaml")["phase4"]["two_view"]["methods"]
    d, t = run_method(name, p4[name], L, R, d_min, nd, lr_check)
    return d.astype(np.float32), t


def run_patchmatch(s, pm, threads=2):
    from mv3d.mvs.patchmatch import patchmatch

    meta = s.meta
    left = left_camera(meta, s.left.shape)
    right = left.with_pose(left.R_cw, left.t_cw - np.array([meta["baseline_m"], 0.0, 0.0]))
    fB = meta["focal_px"] * meta["baseline_m"]
    t = time.perf_counter()
    r = patchmatch(left, s.left, [right], [s.right], fB / 192.0, fB / 1.0, iterations=int(pm["iterations"]),
                   window=int(pm["window"]), stride=int(pm["stride"]), k=1, min_std=float(pm["min_std"]),
                   min_zncc=float(pm["min_zncc"]), max_normal_deg=float(pm["max_normal_deg"]), seed=0,
                   threads=threads)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(np.isfinite(r.depth) & (r.depth > 0), fB / r.depth, np.nan)
    return d.astype(np.float32), time.perf_counter() - t


def _cpu_job(job):
    """One CPU method on one synthetic pair -> rows (+ the disparity map if requested)."""
    (study, method, root, entry, split, idx, ns, deg, keep) = job
    s = load_sample(Path(root) / entry["file"])
    if deg is not None:
        kind, level = deg
        if kind == "baseline":
            s = render_pair(entry["scene"], entry["rig_index"], baseline_m=level)
        else:
            L, R = degradations.apply(s.left, s.right, kind, level, np.random.default_rng([idx, 7]),
                                      s.meta["focal_px"])
            s.left, s.right = L, R
    reg = regions(s, entry["scene"], ns["disc_px"], ns["slant_deg"]) if study == "accuracy" else {"all": s.valid}
    if method == "patchmatch":
        d, t = run_patchmatch(s, ns["pm"])
    else:
        d0, d1 = ns["range"]
        d, t = run_classical(method, s.left, s.right, d0, d1 - d0, ns["lr_check"])
    grp = split if deg is None else f"{deg[0]}={deg[1]:g}"
    rows = rows_for(study, method, grp, idx, entry["scene_seed"], score(d, s, reg), {"time_s": t})
    return rows, (entry["file"], d) if keep else None


def load_model(name, models, device):
    from mv3d.neural.stereo.inference import StereoPredictor

    spec = models["models"][name]
    inf = models["inference"]
    if spec["type"] == "raft_stereo":
        from mv3d.neural.stereo import raft_stereo as rs

        ck = spec["checkpoint"]
        path = ck if ck in rs.CHECKPOINTS else str(REPO_ROOT / ck)
        model, sign = rs.load(path, device=device), -1.0
    else:
        import torch

        from mv3d.neural.stereo.tiny import TinyStereo

        model = TinyStereo()
        model.load_state_dict(torch.load(REPO_ROOT / spec["checkpoint"], map_location="cpu", weights_only=False)["model"])
        sign = 1.0
    return StereoPredictor(model, iters=int(inf["iters"]), sign=sign, divis_by=int(inf["divis_by"]), device=device,
                           mixed_precision=bool(inf["mixed_precision"]))


# --------------------------------------------------------------------------- storage
class Store:
    def __init__(self, out):
        self.dir = Path(out) / "rows"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, study, method):
        return self.dir / f"{study}__{method}.csv"

    def done(self, study, method):
        return self.path(study, method).exists()

    def write(self, study, method, rows):
        with open(self.path(study, method), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    def all_rows(self):
        rows = []
        for p in sorted(self.dir.glob("*.csv")):
            with open(p, newline="") as fh:
                for r in csv.DictReader(fh):
                    r["value"] = float(r["value"])
                    rows.append(r)
        return rows


def save_examples(out, name, maps):
    p = Path(out) / "examples.npz"
    old = dict(np.load(p, allow_pickle=False)) if p.exists() else {}
    for file, d in maps:
        old[f"{name}::{file}"] = d.astype(np.float16)
    np.savez_compressed(p, **old)


# --------------------------------------------------------------------------- studies
def entries_for(root, splits):
    man = json.loads((Path(root) / "manifest.json").read_text())
    return [(e["split"], e) for e in man["pairs"] if e["split"] in splits]


def accuracy_study(p6, models, store, out, which, force):
    st = p6["stereo"]
    nst = models["classical"]
    root = REPO_ROOT / st["dataset"]
    ents = entries_for(root, st["splits"])
    idx_in_split = defaultdict(int)
    numbered = []
    for split, e in ents:
        numbered.append((split, idx_in_split[split], e))
        idx_in_split[split] += 1
    example_files = {e["file"] for split, i, e in numbered if split in ("test", "test_geometry", "test_texture") and i < 3}
    ns = {"disc_px": st["discontinuity_px"], "slant_deg": st["slant_deg"], "range": nst["disparity_range"],
          "lr_check": nst["lr_check_px"], "pm": nst["patchmatch"]}
    if which in ("all", "classical"):
        for method in list(nst["methods"]) + ["patchmatch"]:
            if store.done("accuracy", method) and not force:
                print(f"  accuracy {method}: done (skipped)")
                continue
            t = time.perf_counter()
            sel = [x for x in numbered if method != "patchmatch" or (x[0] == "test" and x[1] < st["patchmatch_pairs"])]
            jobs = [("accuracy", method, str(root), e, split, i, ns, None, e["file"] in example_files)
                    for split, i, e in sel]
            rows, maps = [], []
            with ProcessPoolExecutor(max_workers=int(st["workers"])) as ex:
                for r, m in ex.map(_cpu_job, jobs, chunksize=1):
                    rows += r
                    if m:
                        maps.append(m)
            store.write("accuracy", method, rows)
            save_examples(out, method, maps)
            print(f"  accuracy {method}: {len(jobs)} pairs in {time.perf_counter() - t:.0f} s", flush=True)
    if which in ("all", "learned"):
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        todo = []
        for method in st["learned"]:
            ck = models["models"][method]["checkpoint"]
            if not ck.startswith(("sceneflow", "middlebury")) and not (REPO_ROOT / ck).exists():
                print(f"  accuracy {method}: checkpoint {ck} missing (skipped)")
            elif store.done("accuracy", method) and not force:
                print(f"  accuracy {method}: done (skipped)")
            else:
                todo.append(method)
        if not todo:
            return
        t = time.perf_counter()
        preds = {m: load_model(m, models, dev) for m in todo}
        rows = {m: [] for m in todo}
        maps = {m: [] for m in todo}
        for split, i, e in numbered:  # regions computed once per pair, shared by all models
            s = load_sample(root / e["file"])
            reg = regions(s, e["scene"], ns["disc_px"], ns["slant_deg"])
            for m, pred in preds.items():
                d, dt = pred.timed(s.left, s.right)
                rows[m] += rows_for("accuracy", m, split, i, e["scene_seed"], score(d, s, reg), {"time_s": dt})
                if e["file"] in example_files:
                    maps[m].append((e["file"], d))
        for m in todo:
            store.write("accuracy", m, rows[m])
            save_examples(out, m, maps[m])
        print(f"  accuracy {todo}: {len(numbered)} pairs in {time.perf_counter() - t:.0f} s", flush=True)


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        if header != "Pf":
            raise ValueError("expected a grey PFM")
        w, h = map(int, f.readline().decode().split())
        scale = float(f.readline().decode().strip())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4").reshape(h, w)
    return np.flipud(data).astype(np.float32)


def middlebury_pairs(root):
    out = []
    for d in sorted(Path(root).iterdir()):
        if not (d / "disp0GT.pfm").exists():
            continue
        calib = dict(line.split("=", 1) for line in (d / "calib.txt").read_text().split("\n") if "=" in line)
        K = np.array([[float(x) for x in row.split()] for row in calib["cam0"].strip("[]").split(";")])
        out.append({"name": d.name, "left": cv2.imread(str(d / "im0.png"), cv2.IMREAD_GRAYSCALE),
                    "right": cv2.imread(str(d / "im1.png"), cv2.IMREAD_GRAYSCALE),
                    "left_rgb": cv2.cvtColor(cv2.imread(str(d / "im0.png")), cv2.COLOR_BGR2RGB),
                    "right_rgb": cv2.cvtColor(cv2.imread(str(d / "im1.png")), cv2.COLOR_BGR2RGB),
                    "disp": read_pfm(d / "disp0GT.pfm"), "mask": cv2.imread(str(d / "mask0nocc.png"), 0),
                    "f": K[0, 0], "B_mm": float(calib["baseline"]), "doffs": float(calib["doffs"]),
                    "ndisp": int(calib["ndisp"])})
    return out


def _mb_metrics(d, p):
    g = np.where(np.isfinite(p["disp"]), p["disp"], np.nan)
    nocc = (p["mask"] == 255) & np.isfinite(g)

    def depth(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x + p["doffs"] > 0, p["f"] * p["B_mm"] * 1e-3 / (x + p["doffs"]), np.nan)

    return {"all": disparity_metrics(d, g, nocc, depth)}


def _mb_cpu_job(job):
    method, p, lr = job
    nd = int(np.ceil(p["ndisp"] / 16.0) * 16)
    d, t = run_classical(method, p["left"], p["right"], 0, nd, lr)
    return rows_for("middlebury", method, "middlebury", 0, 0, _mb_metrics(d, p), {"time_s": t}), p["name"]


def middlebury_study(p6, models, store, out, which, force):
    st = p6["stereo"]
    pairs = middlebury_pairs(REPO_ROOT / st["middlebury"])
    print(f"  middlebury: {len(pairs)} pairs")
    if which in ("all", "classical"):
        for method in models["classical"]["methods"]:
            if store.done("middlebury", method) and not force:
                continue
            rows = []
            with ProcessPoolExecutor(max_workers=int(st["workers"])) as ex:
                for i, (r, name) in enumerate(ex.map(_mb_cpu_job, [(method, p, models["classical"]["lr_check_px"])
                                                                    for p in pairs])):
                    for x in r:
                        x["group"] = f"middlebury|{name}"
                        x["trial"] = i
                    rows += r
            store.write("middlebury", method, rows)
            print(f"  middlebury {method}: done", flush=True)
    if which in ("all", "learned"):
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for method in st["middlebury_learned"]:
            ck = models["models"][method]["checkpoint"]
            if not ck.startswith(("sceneflow", "middlebury")) and not (REPO_ROOT / ck).exists():
                continue
            for colour in ("grey", "rgb") if method == "raft_sceneflow" else ("grey",):
                name = method if colour == "grey" else f"{method}_rgb"
                if store.done("middlebury", name) and not force:
                    continue
                pred = load_model(method, models, dev)
                rows, maps = [], []
                for i, p in enumerate(pairs):
                    L, R = (p["left"], p["right"]) if colour == "grey" else (p["left_rgb"], p["right_rgb"])
                    d, dt = pred.timed(L, R)
                    r = rows_for("middlebury", name, f"middlebury|{p['name']}", i, 0, _mb_metrics(d, p),
                                 {"time_s": dt})
                    rows += r
                store.write("middlebury", name, rows)
                print(f"  middlebury {name}: done", flush=True)


def robustness_study(p6, models, store, out, which, force):
    st = p6["stereo"]
    rb = st["robustness"]
    root = REPO_ROOT / st["dataset"]
    ents = [e for split, e in entries_for(root, [rb["split"]])][: int(rb["pairs"])]
    nst = models["classical"]
    ns = {"disc_px": st["discontinuity_px"], "slant_deg": st["slant_deg"], "range": nst["disparity_range"],
          "lr_check": nst["lr_check_px"], "pm": nst["patchmatch"]}
    degs = [(k, float(v)) for k, levels in rb["degradations"].items() for v in levels]
    base_ents = [e for e in ents if e["rig_index"] == 0]
    degs_b = [("baseline", float(b)) for b in rb["baselines_m"]]
    for method in rb["methods"]:
        if store.done("robustness", method) and not force:
            print(f"  robustness {method}: done (skipped)")
            continue
        t = time.perf_counter()
        if method in CLASSICAL:
            if which not in ("all", "classical"):
                continue
            jobs = [("robustness", method, str(root), e, rb["split"], i, ns, dg, False)
                    for dg in degs for i, e in enumerate(ents)]
            jobs += [("robustness", method, str(root), e, rb["split"], i, ns, dg, False)
                     for dg in degs_b for i, e in enumerate(base_ents)]
            rows = []
            with ProcessPoolExecutor(max_workers=int(st["workers"])) as ex:
                for r, _ in ex.map(_cpu_job, jobs, chunksize=2):
                    rows += r
        else:
            if which not in ("all", "learned"):
                continue
            import torch

            ck = models["models"][method]["checkpoint"]
            if not ck.startswith(("sceneflow", "middlebury")) and not (REPO_ROOT / ck).exists():
                print(f"  robustness {method}: checkpoint missing (skipped)")
                continue
            pred = load_model(method, models, "cuda" if torch.cuda.is_available() else "cpu")
            rows = []
            for kind, level in degs + degs_b:
                for i, e in enumerate(ents if kind != "baseline" else base_ents):
                    if kind == "baseline":
                        s = render_pair(e["scene"], e["rig_index"], baseline_m=level)
                    else:
                        s = load_sample(root / e["file"])
                        s.left, s.right = degradations.apply(s.left, s.right, kind, level,
                                                             np.random.default_rng([i, 7]), s.meta["focal_px"])
                    d, dt = pred.timed(s.left, s.right)
                    rows += rows_for("robustness", method, f"{kind}={level:g}", i, e["scene_seed"],
                                     score(d, s, {"all": s.valid}), {"time_s": dt})
            del pred
        store.write("robustness", method, rows)
        print(f"  robustness {method}: {time.perf_counter() - t:.0f} s", flush=True)


def timing_study(p6, models, store, out, force):
    import psutil
    import torch

    st = p6["stereo"]
    tm = st["timing"]
    s = load_sample(REPO_ROOT / st["dataset"] / tm["pair"])
    rows = []
    proc = psutil.Process(os.getpid())
    base = {"study": "timing", "group": "", "trial": 0, "seed": 0}

    def add(method, met):
        for k, v in met.items():
            rows.append(base | {"variant": method, "metric": k, "value": float(v)})

    # classical (CPU, single process, after a warm-up)
    nst = models["classical"]
    d0, d1 = nst["disparity_range"]
    for method in nst["methods"]:
        run_classical(method, s.left, s.right, d0, d1 - d0, nst["lr_check_px"])
        ts = []
        rss = proc.memory_info().rss
        for _ in range(int(tm["cpu_repeats"])):
            ts.append(run_classical(method, s.left, s.right, d0, d1 - d0, nst["lr_check_px"])[1])
        add(f"{method}@cpu", {"latency_median_s": np.median(ts), "latency_p95_s": np.percentile(ts, 95),
                              "rss_increase_mb": (proc.memory_info().rss - rss) / 2**20})
    ts = [run_patchmatch(s, nst["patchmatch"], threads=None)[1]]
    add("patchmatch@cpu", {"latency_median_s": ts[0]})
    from mv3d.neural.stereo.preprocessing import Padder, to_tensor

    for method in ("raft_sceneflow", "raft_ft_full", "tiny_scratch"):
        ck = models["models"][method]["checkpoint"]
        if not ck.startswith(("sceneflow", "middlebury")) and not (REPO_ROOT / ck).exists():
            continue
        for dev in ("cuda", "cpu"):
            if dev == "cuda" and not torch.cuda.is_available():
                continue
            pred = load_model(method, models, dev)
            n_rep = int(tm["gpu_repeats"]) if dev == "cuda" else int(tm["cpu_repeats"])
            for _ in range(int(tm["warmup"]) if dev == "cuda" else 1):
                pred.predict(s.left, s.right)
            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            pre, inf, e2e = [], [], []
            rss = proc.memory_info().rss
            for _ in range(n_rep):
                t0 = time.perf_counter()
                L = to_tensor(s.left, pred.device)
                R = to_tensor(s.right, pred.device)
                pad = Padder(L.shape, pred.divis_by)
                L, R = pad(L, R)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.no_grad():
                    _, fl = pred.model(L, R, iters=pred.iters, test_mode=True)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                d = (pred.sign * pad.unpad(fl.float())[0, 0]).cpu().numpy()
                t3 = time.perf_counter()
                pre.append(t1 - t0)
                inf.append(t2 - t1)
                e2e.append(t3 - t0)
            del d
            n_par = sum(p.numel() for p in pred.model.parameters())
            ckp = REPO_ROOT / ck if not ck.startswith(("sceneflow", "middlebury")) else None
            if ckp is None:
                from mv3d.neural.stereo import raft_stereo as rs

                ckp = rs.checkpoint_path(ck)
            met = {"preprocess_median_s": np.median(pre), "inference_median_s": np.median(inf),
                   "inference_p95_s": np.percentile(inf, 95), "latency_median_s": np.median(e2e),
                   "latency_p95_s": np.percentile(e2e, 95), "parameters": n_par,
                   "checkpoint_mb": ckp.stat().st_size / 2**20, "repeats": n_rep,
                   "rss_increase_mb": (proc.memory_info().rss - rss) / 2**20}
            if dev == "cuda":
                met["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
            add(f"{method}@{dev}", met)
            print(f"  timing {method}@{dev}: {np.median(e2e):.3f} s", flush=True)
            del pred
            torch.cuda.empty_cache()
    from mv3d.evaluation.system_info import collect_system_info

    info = collect_system_info()
    (Path(out) / "timing_system.json").write_text(json.dumps(
        {"system": info, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
         "torch": torch.__version__, "pair": tm["pair"], "image_size": list(s.left.shape)}, indent=1, default=str))
    store.write("timing", "all", rows)


# --------------------------------------------------------------------------- summary
def summarize(store, out):
    acc = defaultdict(list)
    for r in store.all_rows():
        acc[(r["study"], r["variant"], r["group"], r["metric"])].append(r["value"])
    summ: dict = {}
    for (st, v, g, m), vals in acc.items():
        a = np.asarray(vals)
        summ.setdefault(st, {}).setdefault(v, {}).setdefault(g or "all", {})[m] = {
            "mean": float(a.mean()), "median": float(np.median(a)), "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)), "n": int(a.size)}
    # Middlebury: pool per method over pairs into group "middlebury|all"
    for v, groups in summ.get("middlebury", {}).items():
        pooled = defaultdict(list)
        for g, mets in groups.items():
            if re.match(r"middlebury\|", g) and g != "middlebury|all":
                for m, x in mets.items():
                    pooled[m].append(x["mean"])
        groups["middlebury|all"] = {m: {"mean": float(np.mean(x)), "median": float(np.median(x)), "n": len(x)}
                                    for m, x in pooled.items()}
    (Path(out) / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "phase6.yaml"))
    ap.add_argument("--models", default=str(REPO_ROOT / "configs" / "neural_stereo.yaml"))
    ap.add_argument("--only", choices=["accuracy", "middlebury", "robustness", "timing"], action="append")
    ap.add_argument("--methods", choices=["all", "classical", "learned"], default="all")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--dataset", default=None, help="override phase6.stereo.dataset")
    ap.add_argument("--workers", type=int, default=None, help="override phase6.stereo.workers (CPU processes)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    p6 = cfg["phase6"]
    if args.dataset:
        p6["stereo"]["dataset"] = args.dataset
    if args.workers:
        p6["stereo"]["workers"] = args.workers
    models = load_config(args.models)
    out = Path(args.out_dir) if args.out_dir else REPO_ROOT / p6["output_dir"] / "stereo"
    out.mkdir(parents=True, exist_ok=True)
    store = Store(out)
    t = time.perf_counter()
    if not args.summarize:
        for st in args.only or ["accuracy", "middlebury", "robustness"]:
            print(f"[{st}]", flush=True)
            if st == "accuracy":
                accuracy_study(p6, models, store, out, args.methods, args.force)
            elif st == "middlebury":
                middlebury_study(p6, models, store, out, args.methods, args.force)
            elif st == "robustness":
                robustness_study(p6, models, store, out, args.methods, args.force)
            else:
                timing_study(p6, models, store, out, args.force)
    summarize(store, out)
    print(f"done in {time.perf_counter() - t:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
