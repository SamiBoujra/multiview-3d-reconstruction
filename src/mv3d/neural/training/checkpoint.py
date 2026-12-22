"""Training checkpoints: model, optimiser, scheduler, scaler, step and metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save(path: str | Path, model, optimizer=None, scheduler=None, scaler=None, step: int = 0,
         meta: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "step": int(step), "meta": meta or {}}
    for k, o in (("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
        if o is not None:
            state[k] = o.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return path


def load(path: str | Path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu") -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    for k, o in (("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
        if o is not None and k in state:
            o.load_state_dict(state[k])
    return {"step": state.get("step", 0), "meta": state.get("meta", {})}
