"""YAML configuration loading with single inheritance and dotted overrides.

A config file may contain a top-level ``_base_`` key naming another YAML file
(path relative to the including file). The base is loaded first and the child
is deep-merged on top of it: mappings merge recursively, all other values
(including lists) are replaced.

Overrides use the form ``"dataset.noise.sigma_px=0.5"``; the right-hand side is
parsed with ``yaml.safe_load`` so numbers, booleans and lists are typed.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

BASE_KEY = "_base_"


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``override`` merged recursively into ``base``."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """Load a YAML config, resolving ``_base_`` chains and applying overrides."""
    cfg = _load_with_bases(Path(path).resolve(), seen=())
    for item in overrides:
        apply_override(cfg, item)
    return cfg


def _load_with_bases(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    if path in seen:
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise ValueError(f"Circular _base_ reference: {chain}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top level of {path} must be a mapping")
    base_name = data.pop(BASE_KEY, None)
    if base_name is None:
        return data
    base = _load_with_bases((path.parent / base_name).resolve(), seen=(*seen, path))
    return deep_merge(base, data)


def apply_override(cfg: dict[str, Any], item: str) -> None:
    """Apply a single ``a.b.c=value`` override in place.

    The key path must already exist (typos fail loudly instead of silently
    creating unused keys).
    """
    if "=" not in item:
        raise ValueError(f"Override must look like key.path=value, got {item!r}")
    key_path, raw = item.split("=", 1)
    keys = key_path.strip().split(".")
    node: Any = cfg
    for k in keys[:-1]:
        if not isinstance(node, dict) or k not in node:
            raise KeyError(f"Unknown config key {key_path!r} (missing {k!r})")
        node = node[k]
    if not isinstance(node, dict) or keys[-1] not in node:
        raise KeyError(f"Unknown config key {key_path!r}")
    node[keys[-1]] = yaml.safe_load(raw)


def config_hash(cfg: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON form of a config (key order independent)."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dump_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)
