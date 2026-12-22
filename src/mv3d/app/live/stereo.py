"""Live two-view stereo on a benchmark pair (Phase 4/5 classical code, Phase 6 networks).

The evaluation is the Phase 6 one, imported from ``experiments/phase6_stereo.py`` (``score``,
``regions``, ``run_classical``, ``run_patchmatch``, ``load_model``), so a live number is directly
comparable with the cached benchmark row of the same pair and method (same mask, same metrics).
The pair is read from the generated dataset when present, otherwise re-rendered from its manifest
entry (``render_pair`` is deterministic).
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from .common import REPO_ROOT, STEREO_DATASET, checkpoint_status, device_label, experiments_on_path, torch_status

_MODELS: dict[tuple[str, str], Any] = {}


def manifest_entry(file: str) -> dict[str, Any]:
    man = json.loads((STEREO_DATASET / "manifest.json").read_text())
    for e in man["pairs"]:
        if e["file"] == file:
            return e
    raise KeyError(file)


def load_pair(file: str, scene_spec: dict | None = None, rig_index: int | None = None):
    """A :class:`StereoSample` from the dataset, or re-rendered from ``scene_spec`` / ``rig_index``."""
    from mv3d.datasets.stereo_synthetic import load_sample, render_pair

    p = STEREO_DATASET / file
    if p.exists():
        return load_sample(p)
    if scene_spec is None:
        e = manifest_entry(file)
        scene_spec, rig_index = e["scene"], e["rig_index"]
    return render_pair(scene_spec, int(rig_index))


def predict(method: str, left: np.ndarray, right: np.ndarray, meta: dict, device: str | None = None):
    """Disparity map (NaN = no estimate), seconds, hardware label."""
    experiments_on_path()
    from mv3d.core.config import load_config

    models = load_config(REPO_ROOT / "configs" / "neural_stereo.yaml")
    if method == "patchmatch":
        from types import SimpleNamespace

        from phase6_stereo import run_patchmatch

        s = SimpleNamespace(left=left, right=right, meta=meta)
        d, t = run_patchmatch(s, models["classical"]["patchmatch"], threads=4)
        return d, t, device_label("cpu")
    if method in models["classical"]["methods"]:
        from phase6_stereo import run_classical

        d0, d1 = models["classical"]["disparity_range"]
        d, t = run_classical(method, left, right, d0, d1 - d0, models["classical"]["lr_check_px"])
        return d, t, device_label("cpu")
    ok, why = checkpoint_status(method)
    if not ok:
        raise RuntimeError(f"{method} unavailable: {why}")
    from phase6_stereo import load_model

    dev = device or torch_status()["device"]
    key = (method, dev)
    if key not in _MODELS:
        _MODELS[key] = load_model(method, models, dev)
    pred = _MODELS[key]
    pred.timed(left, right)  # warm-up (kernels, allocator); the reported time is the second call
    d, t = pred.timed(left, right)
    return d, t, device_label(dev)


def evaluate(d: np.ndarray, sample, scene_spec: dict | None) -> dict[str, dict[str, float]]:
    experiments_on_path()
    from phase6_stereo import regions, score

    from mv3d.core.config import load_config

    st = load_config(REPO_ROOT / "configs" / "phase6.yaml")["phase6"]["stereo"]
    reg = regions(sample, scene_spec, st["discontinuity_px"], st["slant_deg"])
    return {r: {k: float(v) for k, v in m.items()} for r, m in score(d, sample, reg).items()}


def stereo_job(params: dict[str, Any], progress=None) -> dict[str, Any]:
    """Worker entry point. ``params``: file, methods, optional degradation (kind, level), device."""
    from mv3d.datasets import degradations
    from mv3d.datasets.stereo_synthetic import render_pair

    file = params["file"]
    e = manifest_entry(file) if (STEREO_DATASET / "manifest.json").exists() else params.get("entry")
    if e is None:
        raise RuntimeError("stereo dataset manifest not found (python scripts/prepare_neural_dataset.py)")
    if progress:
        progress(0.02, f"loading {file}")
    deg = params.get("degradation")
    if deg and deg[0] == "baseline":
        s = render_pair(e["scene"], e["rig_index"], baseline_m=float(deg[1]))
    else:
        s = load_pair(file, e["scene"], e["rig_index"])
        if deg:
            s.left, s.right = degradations.apply(s.left, s.right, deg[0], float(deg[1]),
                                                 np.random.default_rng([int(params.get("pair_index", 0)), 7]),
                                                 s.meta["focal_px"])
    out = {"file": file, "left": s.left, "right": s.right, "disparity": np.where(s.valid, s.disparity, np.nan),
           "valid": s.valid, "occluded": s.occluded, "meta": s.meta, "degradation": deg, "results": {}, "errors": {}}
    methods = params["methods"]
    for k, m in enumerate(methods):
        if progress:
            progress(0.05 + 0.9 * k / len(methods), f"running {m}")
        try:
            t = time.perf_counter()
            d, dt, hw = predict(m, s.left, s.right, s.meta, params.get("device"))
            met = evaluate(d, s, e["scene"])
            out["results"][m] = {"disparity": d.astype(np.float32), "time_s": dt, "hardware": hw, "metrics": met,
                                 "wall_s": time.perf_counter() - t}
        except Exception as exc:  # noqa: BLE001 - reported per method in the GUI
            out["errors"][m] = f"{type(exc).__name__}: {exc}"
    return out
