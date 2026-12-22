"""Build the Reconstruction Lab demo bundle from saved experiment outputs (see mv3d.app.results.bundle).

Inputs: ``outputs/experiments/phase{1..6}``, ``outputs/experiments/phase6_5`` (optional),
``outputs/training/<run>/history.json``, ``outputs/mlflow/mlflow.db`` (optional), the stereo dataset
``data/neural_stereo/stereo_v1`` and the configs (scenes are re-rendered deterministically).

What is copied and what is recomputed (also written to ``manifest.json``):

* copied: experiment summaries and results rows, saved disparity maps, saved fused clouds (display
  subsample), training histories, MLflow parameters;
* recomputed with the recorded seeds and configuration: the rendered scenes (cameras, surfaces,
  images), the SfM reconstructions of scenes 4000/4001 (with and without bundle adjustment), the
  matching example (scene 3000, views 0/2), and, with ``--gpu``, the predictions on the two failure
  pairs. Recomputed quantities that also exist in the saved results are checked against them and the
  differences are recorded.

Local absolute paths are removed from copied JSON (marked ``redacted`` in the manifest).

Usage:  python scripts/build_demo_bundle.py [--out demo/bundle] [--profile full|lite] [--gpu]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from mv3d.app.results.bundle import BUNDLE_VERSION  # noqa: E402

OUT_EXP = REPO_ROOT / "outputs" / "experiments"
P6 = OUT_EXP / "phase6"
P65 = OUT_EXP / "phase6_5"
TRAINING = REPO_ROOT / "outputs" / "training"
DATASET = REPO_ROOT / "data" / "neural_stereo" / "stereo_v1"

SUMMARIES = {
    "phase1": OUT_EXP / "phase1" / "summary.json", "phase2": OUT_EXP / "phase2" / "summary.json",
    "phase3": OUT_EXP / "phase3" / "summary.json", "phase4": OUT_EXP / "phase4" / "summary.json",
    "phase5": OUT_EXP / "phase5" / "summary.json",
    "phase6_stereo": P6 / "stereo" / "summary.json", "phase6_timing_system": P6 / "stereo" / "timing_system.json",
    "phase6_matching": P6 / "matching" / "summary_matching.json", "phase6_sfm": P6 / "matching" / "summary_sfm.json",
    "phase6_reconstruction": P6 / "reconstruction" / "summary.json",
    "phase6_5_reconstruction_tiny": P65 / "reconstruction_tiny" / "summary.json",
    "phase6_5_reconstruction_scene4001": P65 / "reconstruction_scene4001" / "summary.json",
}
RECORDS = {  # name: (path, row filter)
    "phase4": (OUT_EXP / "phase4" / "results.csv", lambda r: r["study"] == "mvs"),
    "phase5": (OUT_EXP / "phase5" / "results.csv", lambda r: r["study"] == "fusion"),
    "phase6_reconstruction": (P6 / "reconstruction" / "results.csv", None),
    "phase6_5_reconstruction_tiny": (P65 / "reconstruction_tiny" / "results.csv", None),
    "phase6_5_reconstruction_scene4001": (P65 / "reconstruction_scene4001" / "results.csv", None),
}
STEREO_METHODS = ("bm_zncc", "sgm_zncc", "sgm_census", "opencv_sgbm", "patchmatch", "raft_sceneflow",
                  "raft_middlebury", "raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch")
FAILURE_PAIRS = ("test/s800039_r0.npz", "test_geometry/s810004_r1.npz")  # Phase 6 report, sections 10-11
FAILURE_METHODS = ("sgm_census", "opencv_sgbm", "raft_sceneflow", "raft_ft_frozen_encoder", "raft_ft_full",
                   "tiny_scratch")
# quantize: cloud coordinates as uint16 on the cloud's bounding box (step < 0.05 mm for the ~3 m
# scenes, far below the 1 cm display voxel) and distances as float16; the loader dequantises.
PROFILES = {"full": {"pairs_per_split": 3, "cloud_points": 120_000, "scene_images": 8, "quantize": False},
            "lite": {"pairs_per_split": 1, "cloud_points": 30_000, "scene_images": 4, "quantize": True}}


# ----------------------------------------------------------------------------- helpers
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).name


def redact(x):
    """Remove local absolute paths (and the interpreter path) from JSON copied into the bundle."""
    root = str(REPO_ROOT)
    home = str(Path.home())
    if isinstance(x, dict):
        return {k: redact(v) for k, v in x.items() if k != "executable"}
    if isinstance(x, list):
        return [redact(v) for v in x]
    if isinstance(x, str):
        for a, b in ((root, "<repo>"), (root.replace("\\", "/"), "<repo>"), (home, "<home>"),
                     (home.replace("\\", "/"), "<home>")):
            x = x.replace(a, b)
        return x
    return x


class Builder:
    def __init__(self, out: Path, profile: str, gpu: bool):
        self.out, self.prof, self.gpu = out, PROFILES[profile], gpu
        self.profile = profile
        self.sources: dict[str, dict] = {}
        self.notes: dict[str, str] = {}
        self.checks: dict[str, object] = {}
        self.scenes: dict[int, tuple] = {}

    def src(self, name: str, path: Path, note: str | None = None):
        path = Path(path)
        self.sources[name] = {"path": rel(path), "sha256": sha256(path), "bytes": path.stat().st_size}
        if note:
            self.notes[name] = note

    def dump(self, relpath: str, obj) -> Path:
        p = self.out / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")
        return p

    def savez(self, relpath: str, **arrays) -> Path:
        p = self.out / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrays)
        return p

    # ------------------------------------------------------------------ 1-2 summaries and records
    def summaries(self):
        for name, p in SUMMARIES.items():
            if not p.exists():
                print(f"  summary {name}: missing ({rel(p)}), skipped")
                continue
            self.dump(f"summaries/{name}.json", redact(json.loads(p.read_text())))
            self.src(f"summaries/{name}", p, "copied; local paths redacted")
        for name, (p, keep) in RECORDS.items():
            if not p.exists():
                print(f"  records {name}: missing, skipped")
                continue
            with open(p, newline="") as fh:
                rows = list(csv.DictReader(fh))
            sel = [r for r in rows if keep is None or keep(r)]
            q = self.out / "records" / f"{name}.csv"
            q.parent.mkdir(parents=True, exist_ok=True)
            with open(q, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(sel)
            self.src(f"records/{name}", p, f"rows kept: {len(sel)} of {len(rows)}"
                     + ("" if keep is None else " (dense-reconstruction rows only)"))

    # ------------------------------------------------------------------ 3 stereo pairs
    def stereo(self):
        from mv3d.datasets.stereo_synthetic import load_sample

        ex = P6 / "stereo" / "examples.npz"
        z = np.load(ex)
        man = json.loads((DATASET / "manifest.json").read_text())
        index = {}
        counter: dict[str, int] = {}
        for e in man["pairs"]:
            index[e["file"]] = (e, counter.get(e["split"], 0))
            counter[e["split"]] = counter.get(e["split"], 0) + 1
        saved = sorted({k.split("::", 1)[1] for k in z.files})
        keep = [f for f in saved if int(f.split("_r")[-1].split(".")[0]) < self.prof["pairs_per_split"]]
        files = keep + (list(FAILURE_PAIRS) if self.gpu else [])
        rows = self._stereo_rows(files, index)
        pairs_meta, arrays, preds = [], {}, {}
        for f in files:
            e, i = index[f]
            s = load_sample(DATASET / f)
            for k in ("left", "right"):
                arrays[f"{f}::{k}"] = getattr(s, k)
            arrays[f"{f}::disparity"] = np.where(s.valid, s.disparity, np.nan).astype(np.float32)
            arrays[f"{f}::valid"], arrays[f"{f}::occluded"] = s.valid, s.occluded
            arrays[f"{f}::texture_class"] = s.texture_class
            entry = {"id": f, "split": e["split"], "index": i, "scene_seed": e["scene_seed"],
                     "rig_index": e["rig_index"], "family": e["family"], "meta": s.meta,
                     "metrics": rows.get(f, {}), "kind": "benchmark example" if f in keep else "failure case",
                     "predictions": {}}
            for m in STEREO_METHODS:
                k = f"{m}::{f}"
                if k in z.files:
                    preds[k] = z[k]
                    entry["predictions"][m] = "saved (outputs/experiments/phase6/stereo/examples.npz)"
            pairs_meta.append(entry)
        if self.gpu:
            self._failure_predictions(pairs_meta, preds, index)
        self.savez("stereo/pairs.npz", **arrays)
        self.savez("stereo/predictions.npz", **preds)
        self.dump("stereo/pairs.json", pairs_meta)
        self.src("stereo/predictions", ex, "float16 maps of the saved examples; failure-case maps recomputed "
                                           "(see pairs.json -> predictions)")
        self.src("stereo/pairs", DATASET / "manifest.json", "images and ground truth from data/neural_stereo/stereo_v1")
        print(f"  stereo: {len(files)} pairs, {len(preds)} disparity maps")

    def _stereo_rows(self, files, index):
        want = {}
        for f in files:
            e, i = index[f]
            want[(e["split"], str(i), str(e["scene_seed"]))] = f
        out: dict[str, dict] = {}
        for p in sorted((P6 / "stereo" / "rows").glob("accuracy__*.csv")):
            method = p.stem.split("__", 1)[1]
            with open(p, newline="") as fh:
                for r in csv.DictReader(fh):
                    split, region = r["group"].split("|", 1)
                    f = want.get((split, r["trial"], r["seed"]))
                    if f:
                        out.setdefault(f, {}).setdefault(method, {}).setdefault(region, {})[r["metric"]] = float(r["value"])
            self.src(f"stereo/rows/{method}", p, "per-pair rows of the example pairs")
        return out

    def _failure_predictions(self, pairs_meta, preds, index):
        from mv3d.app.live.stereo import evaluate, predict

        for entry in pairs_meta:
            if entry["kind"] != "failure case":
                continue
            f = entry["id"]
            e, _ = index[f]
            from mv3d.datasets.stereo_synthetic import load_sample

            s = load_sample(DATASET / f)
            checks = {}
            for m in FAILURE_METHODS:
                d, t, hw = predict(m, s.left, s.right, s.meta)
                preds[f"{m}::{f}"] = d.astype(np.float16)
                epe = evaluate(d, s, e["scene"])["all"].get("epe", np.nan)
                saved = entry["metrics"].get(m, {}).get("all", {}).get("epe", np.nan)
                checks[m] = {"epe_recomputed": epe, "epe_saved": saved, "abs_diff": abs(epe - saved), "hardware": hw}
                entry["predictions"][m] = f"recomputed by build_demo_bundle.py ({hw})"
            self.checks[f"failure_case::{f}"] = checks
            print(f"  failure case {f}: " + ", ".join(f"{m} {c['epe_recomputed']:.3f}/{c['epe_saved']:.3f}"
                                                         for m, c in checks.items()))

    # ------------------------------------------------------------------ 4 scenes (SfM)
    def scene(self, seed: int):
        from mv3d.app.live.scene import mesh_quads
        from mv3d.app.live.sfm import render_scene, scene_sfm, sfm_metrics

        t = time.perf_counter()
        sb = render_scene(seed)
        cfg, cams, scene = sb
        self.scenes[seed] = sb
        r = scene_sfm(seed, scene_bundle=sb)
        r0 = scene_sfm(seed, ba_mode="none", scene_bundle=sb)
        V = len(cams)
        step = max(1, V // self.prof["scene_images"])
        views = list(range(0, V, step))[: self.prof["scene_images"]]
        arrays = {"K": cams[0].intrinsics.K, "R_gt": np.stack([c.R_cw for c in cams]),
                  "t_gt": np.stack([c.t_cw for c in cams]), "mesh": mesh_quads(scene.faces),
                  "images": np.stack([scene.views[v].image for v in views]), "image_views": np.array(views)}
        for tag, rr in (("", r), ("noba_", r0)):
            arrays |= {f"{tag}R_sfm": rr["R_sfm"], f"{tag}t_sfm": rr["t_sfm"], f"{tag}registered": rr["registered"],
                       f"{tag}points": rr["points"].astype(np.float32),
                       f"{tag}point_dist": rr["point_surface_dist_m"].astype(np.float32),
                       f"{tag}track_length": rr["track_length"].astype(np.int16),
                       f"{tag}point_first_step": rr["point_first_view"].astype(np.int16),
                       f"{tag}obs_reproj_err": rr["obs_reproj_err_px"].astype(np.float32),
                       f"{tag}rot_err_deg": rr["rot_err_deg"], f"{tag}center_err_m": rr["center_err_m"]}
        saved = json.loads(SUMMARIES["phase6_reconstruction"].read_text())["setup"]["all"]
        k = seed - 4000
        check = {"registered_recomputed": int(r["registered"].sum()),
                 "registered_saved": saved["registered"]["values"][k] if k < len(saved["registered"]["values"]) else None}
        self.checks[f"scene::{seed}"] = check
        meta = {"seed": seed, "width": cams[0].intrinsics.width, "height": cams[0].intrinsics.height,
                "views": V, "image_views": views,
                "sfm": {"ba_mode": r["ba_mode"], "metrics": sfm_metrics(r), "registration_order": r["registration_order"],
                        "init_pair": r["init_pair"], "ba_log": r["ba_log"], "sim": r["sim"], "timings_s": r["timings_s"]},
                "sfm_noba": {"ba_mode": r0["ba_mode"], "metrics": sfm_metrics(r0),
                             "registration_order": r0["registration_order"]},
                "provenance": "re-rendered and re-run with the recorded seed and configs/phase6.yaml "
                              "(experiments/phase5_patchmatch.prepare + the Phase 3 SIFT pipeline); "
                              "BA mode 'none' is a Phase 6.5 comparison run", "check": check}
        self.savez(f"scenes/scene_{seed}.npz", **arrays)
        self.dump(f"scenes/scene_{seed}.json", meta)
        self.src(f"scenes/scene_{seed}", REPO_ROOT / "configs" / "phase6.yaml", "recomputed (deterministic)")
        print(f"  scene {seed}: SfM {sfm_metrics(r)['registered']}/{V} registered "
              f"(saved: {check['registered_saved']}), no-BA {sfm_metrics(r0)['registered']}/{V}, "
              f"{time.perf_counter() - t:.0f} s")
        return r

    # ------------------------------------------------------------------ 5 clouds
    def _cloud_arrays(self, P, D, g) -> dict:
        if not self.prof["quantize"] or not len(P):
            return {"points": np.asarray(P, np.float32), "dist": np.asarray(D, np.float32), "grey": g}
        P = np.asarray(P, np.float64)
        lo = P.min(0)
        scale = np.maximum(P.max(0) - lo, 1e-9) / 65535.0
        q = np.round((P - lo) / scale).astype(np.uint16)
        return {"points_q": q, "origin": lo, "scale": scale, "dist": np.asarray(D, np.float16), "grey": g}

    def clouds(self, sparse: dict[int, dict]):
        from mv3d.app.live.scene import grey_values

        rng = np.random.default_rng(0)
        specs = []  # (key, scene, method, pose, record_set, npz, prefix, sep)
        p4 = OUT_EXP / "phase4" / "examples.npz"
        specs += [(f"4000__plane_sweep__{p}", 4000, "plane_sweep", p, "phase4", p4, f"fusion_{p}_", "")
                  for p in ("ground_truth", "sfm")]
        p5 = OUT_EXP / "phase5" / "examples.npz"
        z5 = np.load(p5)
        s5 = int(z5["fusion__pm_init_sweep_ground_truth__trial"]) + 4000
        specs += [(f"{s5}__plane_sweep__ground_truth", s5, "plane_sweep", "ground_truth", "phase5", p5,
                   "fusion__sweep_ground_truth__", ""),
                  (f"{s5}__patchmatch__ground_truth", s5, "patchmatch", "ground_truth", "phase5", p5,
                   "fusion__pm_init_sweep_ground_truth__", ""),
                  (f"{s5}__patchmatch__sfm", s5, "patchmatch", "sfm", "phase5", p5, "fusion__pm_init_sweep_sfm__", "")]
        for rs, path in (("phase6_reconstruction", P6 / "reconstruction" / "examples.npz"),
                         ("phase6_5_reconstruction_tiny", P65 / "reconstruction_tiny" / "examples.npz"),
                         ("phase6_5_reconstruction_scene4001", P65 / "reconstruction_scene4001" / "examples.npz")):
            if not path.exists():
                continue
            z = np.load(path)
            for k in z.files:
                if k.endswith("::points"):
                    v = k[: -len("::points")]
                    pose = "ground_truth" if v.endswith("_ground_truth") else "sfm"
                    method = v[: -len(pose) - 1]
                    seed = 4000 + int(z[f"{v}::trial"])
                    specs.append((f"{seed}__{method}__{pose}", seed, method, pose, rs, path, f"{v}::", ""))
        index = []
        for key, seed, method, pose, rs, path, prefix, _ in specs:
            z = np.load(path)
            P = z[prefix + "points"]
            D = z[prefix + "dist"]
            n0 = len(P)
            if n0 > self.prof["cloud_points"]:
                sel = np.sort(rng.choice(n0, self.prof["cloud_points"], replace=False))
                P, D = P[sel], D[sel]
            cfg, cams, scene = self.scenes[seed] if seed in self.scenes else self._scene_only(seed)
            g = grey_values(P, cams, [v.image for v in scene.views], [v.depth for v in scene.views])
            self.savez(f"clouds/{key}.npz", **self._cloud_arrays(P, D, g))
            index.append({"key": key, "scene": seed, "method": method, "pose": pose, "record_set": rs,
                          "source": rel(path), "source_key": prefix + "points", "points_source": int(n0),
                          "points_bundle": int(len(P)),
                          "note": "saved fused cloud (min_consistent = 2), 1 cm voxel display subsample"
                                  + ("" if n0 == len(P) else f", random subsample {len(P)} of {n0}")})
            self.src(f"clouds/{key}", path)
        for seed, r in sparse.items():
            key = f"{seed}__sparse_sfm__sfm"
            cfg, cams, scene = self.scenes[seed]
            g = grey_values(r["points"], cams, [v.image for v in scene.views], [v.depth for v in scene.views])
            self.savez(f"clouds/{key}.npz", **self._cloud_arrays(r["points"], r["point_surface_dist_m"], g))
            index.append({"key": key, "scene": seed, "method": "sparse_sfm", "pose": "sfm", "record_set": "phase4",
                          "source": "recomputed (scenes/scene_%d)" % seed, "source_key": "points",
                          "points_source": int(len(r["points"])), "points_bundle": int(len(r["points"])),
                          "note": "sparse SfM points, recomputed with the recorded seed, Sim(3)-aligned"})
        self.dump("clouds/index.json", index)
        print(f"  clouds: {len(index)}")

    def _scene_only(self, seed):
        from mv3d.app.live.sfm import render_scene

        self.scenes[seed] = render_scene(seed)
        return self.scenes[seed]

    # ------------------------------------------------------------------ 6 matching
    def matching(self):
        from mv3d.app.live.common import lightglue_status
        from mv3d.app.live.matching import MATCHERS, render_pair, run_matcher, summarize

        scene, cams, seed = render_pair(2)
        i, j = 0, 2
        arrays = {"image_i": scene.views[i].image, "image_j": scene.views[j].image,
                  "K": cams[i].intrinsics.K, "R_i": cams[i].R_cw, "t_i": cams[i].t_cw, "R_j": cams[j].R_cw,
                  "t_j": cams[j].t_cw}
        meta = {"scene_seed": seed, "views": [i, j], "angle_deg": 45.0, "methods": {}, "skipped": {}}
        for m in MATCHERS:
            if "lightglue" in m and not (self.gpu and lightglue_status()[0]):
                meta["skipped"][m] = "run the builder with --gpu (LightGlue) to include it"
                continue
            r = run_matcher(m, scene.views[i].image, scene.views[j].image, cams[i], cams[j], scene.faces)
            for k in ("kp_i", "kp_j", "matches", "inliers", "correct"):
                arrays[f"{m}::{k}"] = r[k]
            meta["methods"][m] = summarize(r) | {"device": r["device"]}
            print(f"  matching {m}: {meta['methods'][m]['putative']} putative, {meta['methods'][m]['verified']} "
                  f"verified, {meta['methods'][m]['correct']} correct ({r['device']})")
        self.savez("matching/pair.npz", **arrays)
        self.dump("matching/pair.json", meta)
        self.src("matching/pair", REPO_ROOT / "configs" / "phase6.yaml", "recomputed (scene 3000 views 0/2)")

    # ------------------------------------------------------------------ 7 training
    def training(self):
        runs = {}
        for run in ("raft_ft_frozen_encoder", "raft_ft_full", "tiny_scratch"):
            p = TRAINING / run / "history.json"
            if not p.exists():
                continue
            h = redact(json.loads(p.read_text()))
            for k in ("best_checkpoint", "last_checkpoint"):
                if k in h["summary"]:
                    h["summary"][k] = Path(h["summary"][k].replace("<repo>", ".")).as_posix()
            self.dump(f"training/{run}.json", h)
            self.src(f"training/{run}", p, "copied; local paths made relative")
            idf = TRAINING / run / "mlflow_run_id.txt"
            runs[run] = idf.read_text().strip() if idf.exists() else None
        ml = {"tracking": "outputs/mlflow/mlflow.db", "runs": {}}
        db = REPO_ROOT / "outputs" / "mlflow" / "mlflow.db"
        if db.exists():
            try:
                import mlflow

                client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{db.as_posix()}")
                for run, rid in runs.items():
                    if not rid:
                        continue
                    r = client.get_run(rid)
                    ml["runs"][run] = {"run_id": rid, "status": r.info.status, "start_time_ms": r.info.start_time,
                                       "end_time_ms": r.info.end_time, "params": redact(dict(r.data.params)),
                                       "final_metrics": {k: float(v) for k, v in r.data.metrics.items()},
                                       "experiment_id": r.info.experiment_id}
                self.src("training/mlflow", db, "params, status and final metrics of the three runs; "
                                                "user/source tags not exported")
            except Exception as exc:  # noqa: BLE001
                ml["error"] = f"{type(exc).__name__}: {exc}"
        man = json.loads((DATASET / "manifest.json").read_text())
        splits = {}
        for e in man["pairs"]:
            s = splits.setdefault(e["split"], {"pairs": 0, "scenes": set(), "family": e["family"],
                                               "class_fractions": [], "disparity_max_px": []})
            s["pairs"] += 1
            s["scenes"].add(e["scene_seed"])
            meta = e.get("meta", {})
            if "class_fractions" in meta:
                s["class_fractions"].append(meta["class_fractions"])
            if "disparity_max_px" in meta:
                s["disparity_max_px"].append(meta["disparity_max_px"])
        ds = {"name": man["name"], "generator_git_commit": man.get("git_commit"), "num_pairs": man["num_pairs"],
              "config": man["config"], "splits": {}}
        for k, s in splits.items():
            cf = s["class_fractions"]
            ds["splits"][k] = {"pairs": s["pairs"], "scenes": len(s["scenes"]), "family": s["family"],
                               "mean_class_fractions": {c: float(np.mean([x[c] for x in cf])) for c in cf[0]} if cf else {},
                               "disparity_max_px_median": float(np.median(s["disparity_max_px"]))
                               if s["disparity_max_px"] else None}
        self.dump("training/mlflow.json", ml | {"dataset": ds})
        self.src("training/dataset", DATASET / "manifest.json", "split sizes and class fractions")
        print(f"  training: {len(runs)} runs, MLflow runs exported: {len(ml['runs'])}")

    # ------------------------------------------------------------------ manifest
    def manifest(self):
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip())
        ts = json.loads(SUMMARIES["phase6_timing_system"].read_text())["system"]
        hw = {"cpu": ts["cpu"]["name"], "logical_cores": ts["cpu"]["logical_cores"],
              "gpu": ts["gpu"]["gpus"][0]["name"] if ts["gpu"].get("gpus") else None,
              "gpu_memory_mib": ts["gpu"]["gpus"][0]["memory_total_mib"] if ts["gpu"].get("gpus") else None,
              "torch": ts["torch"]["version"], "os": ts["os"]["platform"], "collected_utc": ts["collected_utc"],
              "note": "hardware of the Phase 6 timing study (outputs/experiments/phase6/stereo/timing_system.json)"}
        size = sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file())
        mf = {"bundle_version": BUNDLE_VERSION, "profile": self.profile, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_commit": commit, "git_dirty": dirty, "builder": "scripts/build_demo_bundle.py",
              "hardware": hw, "sources": self.sources, "notes": self.notes, "checks": self.checks,
              "bytes_without_manifest": size}
        self.dump("manifest.json", mf)
        return size


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO_ROOT / "demo" / "bundle"))
    ap.add_argument("--profile", choices=sorted(PROFILES), default="full")
    ap.add_argument("--gpu", action="store_true", help="also run LightGlue and the failure-case networks")
    ap.add_argument("--only", nargs="+", default=None,
                    choices=["summaries", "stereo", "scenes", "clouds", "matching", "training"])
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and args.only is None:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    b = Builder(out, args.profile, args.gpu)
    if args.only is not None and (out / "manifest.json").exists():  # partial rebuild keeps earlier provenance
        old = json.loads((out / "manifest.json").read_text())
        b.sources, b.notes, b.checks = old.get("sources", {}), old.get("notes", {}), old.get("checks", {})
    todo = args.only or ["summaries", "stereo", "scenes", "clouds", "matching", "training"]
    t = time.perf_counter()
    sparse = {}
    if "summaries" in todo:
        b.summaries()
    if "stereo" in todo:
        b.stereo()
    if "scenes" in todo or "clouds" in todo:
        for seed in (4000, 4001):
            sparse[seed] = b.scene(seed)
    if "clouds" in todo:
        b.clouds(sparse)
    if "matching" in todo:
        b.matching()
    if "training" in todo:
        b.training()
    size = b.manifest()
    print(f"bundle {out} ({args.profile}): {size / 2**20:.1f} MiB in {time.perf_counter() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
