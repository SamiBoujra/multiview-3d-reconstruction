"""Tables built from saved results, each row carrying the exact source of its numbers.

Every function takes already-loaded summary dicts / record lists (so it is testable on small
fixtures) and returns ``list[dict]``. The ``source`` column names the file and the key path inside
it, e.g. ``phase6_stereo › accuracy › raft_ft_full › test|all``. Aggregations are only those used by
the reports (mean over pairs, median over scenes); each table says which one it uses.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

STEREO_SPLITS = ("val", "test", "test_geometry", "test_texture")
REGIONS = ("all", "textured", "weak", "uniform", "repeated", "discontinuity", "slanted", "occluded")
STEREO_METRICS = ("coverage", "epe", "median_err", "rmse", "bad1", "bad2", "bad3", "bad3_incl_missing",
                  "depth_mae_m", "depth_rmse_m", "depth_absrel", "time_s")
TAUS_MM = (1, 2, 5, 10, 20)


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _stat(group: dict, metric: str, stat: str = "mean") -> float:
    return _num(group.get(metric, {}).get(stat)) if isinstance(group.get(metric), dict) else math.nan


# ----------------------------------------------------------------------------- stereo (Phase 6)
def stereo_accuracy(summary: dict, split: str = "test", region: str = "all") -> list[dict]:
    """One row per method: mean over pairs of each per-pair metric (as in the Phase 6 report tables),
    plus the median over pairs of the per-pair EPE."""
    rows = []
    for method, groups in summary.get("accuracy", {}).items():
        g = groups.get(f"{split}|{region}")
        if not g:
            continue
        row = {"method": method, "split": split, "region": region, "pairs": int(_stat(g, "epe", "n"))}
        for m in STEREO_METRICS:
            row[m] = _stat(g, m, "mean")
        row["epe_median_pair"] = _stat(g, "epe", "median")
        row["source"] = f"phase6_stereo › accuracy › {method} › {split}|{region} (mean over pairs)"
        rows.append(row)
    return rows


def stereo_regions(summary: dict, split: str = "test", metric: str = "epe") -> list[dict]:
    rows = []
    for method, groups in summary.get("accuracy", {}).items():
        row = {"method": method, "split": split, "metric": metric}
        for r in REGIONS:
            row[r] = _stat(groups.get(f"{split}|{r}", {}), metric, "mean")
        row["source"] = f"phase6_stereo › accuracy › {method} › {split}|<region> › {metric} (mean over pairs)"
        rows.append(row)
    return rows


def middlebury(summary: dict) -> list[dict]:
    """The pooled group ``middlebury|all`` written by ``phase6_stereo.summarize``: mean over the pairs of the
    per-pair metrics (the per-pair groups are ``middlebury|<name>`` or ``middlebury|<name>|all``)."""
    rows = []
    for method, groups in summary.get("middlebury", {}).items():
        g = groups.get("middlebury|all")
        if not g:
            continue
        row = {"method": method, "pairs": int(_stat(g, "epe", "n"))}
        for m in ("coverage", "epe", "bad1", "bad2", "bad3", "bad3_incl_missing"):
            row[m] = _stat(g, m, "mean")
        row["source"] = f"phase6_stereo › middlebury › {method} › middlebury|all (mean over {row['pairs']} pairs)"
        rows.append(row)
    return rows


def robustness(summary: dict) -> list[dict]:
    rows = []
    for method, groups in summary.get("robustness", {}).items():
        for key, g in groups.items():
            cond, region = key.split("|", 1)
            if region != "all":
                continue
            kind, level = cond.split("=", 1)
            rows.append({"method": method, "degradation": kind, "level": _num(level),
                         "pairs": int(_stat(g, "epe", "n")), "epe": _stat(g, "epe"),
                         "bad3_incl_missing": _stat(g, "bad3_incl_missing"), "coverage": _stat(g, "coverage"),
                         "source": f"phase6_stereo › robustness › {method} › {key} (mean over pairs)"})
    return rows


def timing(summary: dict) -> list[dict]:
    rows = []
    for key, groups in summary.get("timing", {}).items():
        method, device = key.split("@", 1)
        g = groups.get("all", {})
        rows.append({"method": method, "device": device,
                     "latency_median_s": _stat(g, "latency_median_s"), "latency_p95_s": _stat(g, "latency_p95_s"),
                     "inference_median_s": _stat(g, "inference_median_s"),
                     "gpu_peak_mb": _stat(g, "gpu_peak_mb"), "parameters": _stat(g, "parameters"),
                     "checkpoint_mb": _stat(g, "checkpoint_mb"),
                     "source": f"phase6_stereo › timing › {key} › all"})
    return rows


# ----------------------------------------------------------------------------- dense reconstruction
def dense_records(sources: dict[str, Sequence[dict]]) -> list[dict]:
    """Normalise the fusion rows of Phase 4, Phase 5, Phase 6 and Phase 6.5 into one long table.

    ``sources`` maps a record-set name (``phase4``, ``phase5``, ``phase6_reconstruction``,
    ``phase6_5_reconstruction_tiny``, ...) to its results.csv rows. Output columns: ``record_set, scene,
    method, pose, min_consistent, metric, value``. ``method`` uses the catalogue keys; ``sparse_sfm``
    is the sparse SfM cloud of Phase 4.
    """
    out = []
    for name, rows in sources.items():
        for r in rows:
            v, study, g = r.get("variant", ""), r.get("study", ""), r.get("group", "")
            method = pose = None
            if name == "phase4" and study == "mvs":
                if v.startswith("fused_"):
                    method, pose = "plane_sweep", v[len("fused_"):]
                elif v == "sparse_sfm":
                    method, pose = "sparse_sfm", "sfm"
            elif name == "phase5" and study == "fusion":
                if v.startswith("pm_init_sweep_"):
                    method, pose = "patchmatch", v[len("pm_init_sweep_"):]
            elif name.startswith(("phase6_reconstruction", "phase6_5_reconstruction")) and study == "reconstruction":
                for p in ("ground_truth", "sfm"):
                    if v.endswith("_" + p):
                        method, pose = v[: -len(p) - 1], p
            if method is None:
                continue
            mc = g.split("=", 1)[1] if g.startswith("min_consistent=") else ("" if method == "sparse_sfm" else None)
            if mc is None:
                continue
            out.append({"record_set": name, "scene": int(_num(r["seed"])), "method": method, "pose": pose,
                        "min_consistent": mc, "metric": r["metric"], "value": _num(r["value"])})
    return out


def dense_table(records: Iterable[dict], tau_mm: int = 5, pose: str = "ground_truth", min_consistent: str = "2",
                record_sets: Sequence[str] | None = None) -> list[dict]:
    """One row per (method, scene): precision / recall / F at ``tau_mm`` and the distance metrics."""
    want = {f"precision_{tau_mm}mm": "precision", f"recall_{tau_mm}mm": "recall", f"fscore_{tau_mm}mm": "fscore",
            "accuracy_mean_m": "accuracy_mean_m", "completeness_mean_m": "completeness_mean_m",
            "chamfer_m": "chamfer_m", "num_points": "num_points"}
    acc: dict[tuple, dict] = {}
    for r in records:
        if record_sets is not None and r["record_set"] not in record_sets:
            continue
        if r["pose"] != pose and not (r["method"] == "sparse_sfm" and pose == "sfm"):
            continue
        if r["method"] != "sparse_sfm" and r["min_consistent"] != str(min_consistent):
            continue
        if r["metric"] not in want:
            continue
        key = (r["record_set"], r["method"], r["scene"])
        row = acc.setdefault(key, {"method": r["method"], "scene": r["scene"], "pose": pose, "tau_mm": tau_mm,
                                   "min_consistent": r["min_consistent"],
                                   "source": f"{r['record_set']} results.csv"})
        row[want[r["metric"]]] = r["value"]
    return sorted(acc.values(), key=lambda d: (d["method"], d["scene"]))


def dense_by_threshold(records: Iterable[dict], method: str, scene: int, pose: str = "ground_truth",
                       min_consistent: str = "2", record_sets: Sequence[str] | None = None) -> dict[str, list]:
    """F/P/R against tau for one cloud (only thresholds actually evaluated are returned)."""
    vals: dict[str, dict[int, float]] = defaultdict(dict)
    for r in records:
        if (r["method"], r["scene"], r["pose"]) != (method, scene, pose):
            continue
        if record_sets is not None and r["record_set"] not in record_sets:
            continue
        if method != "sparse_sfm" and r["min_consistent"] != str(min_consistent):
            continue
        for kind in ("precision", "recall", "fscore"):
            for t in TAUS_MM:
                if r["metric"] == f"{kind}_{t}mm":
                    vals[kind][t] = r["value"]
    taus = sorted(set().union(*[set(v) for v in vals.values()])) if vals else []
    return {"tau_mm": taus, **{k: [vals[k].get(t, math.nan) for t in taus] for k in ("precision", "recall", "fscore")}}


# ----------------------------------------------------------------------------- matching / SfM
def matching_table(summary: dict, group: str = "same_ring_45deg") -> list[dict]:
    rows = []
    for method, groups in summary.get("matching", {}).items():
        g, a = groups.get(group, {}), groups.get("all", {})
        rows.append({"method": method, "group": group,
                     "keypoints_per_image": _stat(a, "keypoints_per_image", "median"),
                     "putative_per_pair": _stat(g, "putative_per_pair", "median"),
                     "correct_per_pair": _stat(g, "correct_per_pair", "median"),
                     "precision": _stat(g, "precision", "median"), "recall": _stat(g, "recall", "median"),
                     "verified_per_pair": _stat(g, "verified_per_pair", "median"),
                     "verified_correct_per_pair": _stat(g, "verified_correct_per_pair", "median"),
                     "verified_precision": _stat(g, "verified_precision", "median"),
                     "extract_ms_per_image": _stat(a, "extract_ms_per_image", "median"),
                     "match_ms_per_pair": _stat(g, "match_ms_per_pair", "median"),
                     "source": f"phase6_matching › matching › {method} › {group} (median over 3 scenes)"})
    return rows


def sfm_table(summary: dict) -> list[dict]:
    keys = ("registered_fraction", "num_points", "rotation_err_deg_median", "rotation_err_deg_max",
            "center_err_m_median", "reproj_rms_px", "surface_dist_m_median", "track_length_mean", "time_total_s")
    rows = []
    for method, groups in summary.get("sfm", {}).items():
        g = groups.get("all", {})
        rows.append({"method": method, **{k: _stat(g, k, "median") for k in keys},
                     "source": f"phase6_sfm › sfm › {method} › all (median over 3 scenes)"})
    return rows


# ----------------------------------------------------------------------------- flat records (Phases 1-5)
def filter_records(records: Iterable[dict], **match: Any) -> list[dict]:
    return [r for r in records if all(str(r.get(k)) == str(v) for k, v in match.items())]


def series(records: Iterable[dict], x: str, y: str = "median", **match: Any) -> tuple[list[float], list[float]]:
    pts = sorted((_num(r[x]), _num(r[y])) for r in filter_records(records, **match))
    return [p[0] for p in pts], [p[1] for p in pts]


# ----------------------------------------------------------------------------- utilities
def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of points not dominated when *both* coordinates are minimised (e.g. latency, error)."""
    idx = []
    for i, (x, y) in enumerate(points):
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        dominated = any((x2 <= x and y2 <= y) and (x2 < x or y2 < y)
                        for j, (x2, y2) in enumerate(points) if j != i and math.isfinite(x2) and math.isfinite(y2))
        if not dominated:
            idx.append(i)
    return sorted(idx, key=lambda i: points[i][0])


def write_csv(rows: Sequence[dict], path: str | Path) -> Path:
    path = Path(path)
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def fmt(v: Any, digits: int = 3) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            return "—"
        if v != 0 and (abs(v) >= 1e5 or abs(v) < 10 ** -digits):
            return f"{v:.{digits}g}"
        return f"{v:.{digits}f}"
    return str(v)
