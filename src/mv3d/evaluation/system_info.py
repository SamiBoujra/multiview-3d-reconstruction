"""Hardware/software inventory recorded alongside every benchmark.

Every field comes from a real query. When a query is impossible (tool not
installed, no GPU, unsupported OS) the field is ``None`` and a reason is given
in ``notes``; values are never guessed.
"""

from __future__ import annotations

import datetime as _dt
import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

PACKAGES = ["numpy", "scipy", "opencv-python-headless", "opencv-python", "matplotlib", "PyYAML", "pytest",
            "psutil", "open3d", "torch", "pyvista", "PySide6", "plotly"]
TOOLS = ["git", "colmap", "blender", "nvidia-smi", "nvcc", "docker", "conda", "uv"]


def _run(cmd: list[str], timeout: float = 15.0) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def cpu_name() -> str | None:
    system = platform.system()
    if system == "Windows":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            return None
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            return None
    if system == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return None


def gpu_info() -> dict[str, Any]:
    """Query NVIDIA GPUs through nvidia-smi. Returns ``{'available': False, ...}`` otherwise."""
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "reason": "nvidia-smi not found (no NVIDIA driver or not on PATH)"}
    q = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap,power.limit",
              "--format=csv,noheader,nounits"])
    if not q:
        return {"available": False, "reason": "nvidia-smi present but the query failed"}
    gpus = []
    for line in q.splitlines():
        f = [x.strip() for x in line.split(",")]
        gpus.append({"name": f[0], "memory_total_mib": _num(f[1]), "driver_version": f[2],
                     "compute_capability": f[3] if len(f) > 3 else None,
                     "power_limit_w": _num(f[4]) if len(f) > 4 else None})
    header = _run(["nvidia-smi"]) or ""
    m = re.search(r"CUDA (?:UMD )?Version:\s*([0-9.]+)", header)
    return {"available": True, "source": "nvidia-smi", "gpus": gpus,
            "driver_max_cuda_version": m.group(1) if m else None}


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def nvcc_version() -> str | None:
    out = _run(["nvcc", "--version"])
    if not out:
        return None
    m = re.search(r"release ([0-9.]+)", out)
    return m.group(1) if m else None


def package_versions() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def torch_info() -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except ImportError:
        return {"installed": False}
    info: dict[str, Any] = {"installed": True, "version": torch.__version__,
                            "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        info["device_name"] = torch.cuda.get_device_name(0)
        info["capability"] = list(torch.cuda.get_device_capability(0))
    return info


def tool_versions() -> dict[str, dict[str, Any]]:
    out = {}
    for t in TOOLS:
        path = shutil.which(t)
        out[t] = {"found": path is not None, "path": path}
    if out["git"]["found"]:
        out["git"]["version"] = _run(["git", "--version"])
    if out["colmap"]["found"]:
        out["colmap"]["version"] = (_run(["colmap", "-h"]) or "").splitlines()[0:1]
    if out["blender"]["found"]:
        out["blender"]["version"] = (_run(["blender", "--version"]) or "").splitlines()[0:1]
    if out["nvcc"]["found"]:
        out["nvcc"]["version"] = nvcc_version()
    if out["docker"]["found"]:
        out["docker"]["version"] = _run(["docker", "--version"])
    return out


def git_commit(repo: str | Path = ".") -> str | None:
    return _run(["git", "-C", str(repo), "rev-parse", "HEAD"])


def collect_system_info(repo_root: str | Path = ".") -> dict[str, Any]:
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(str(Path(repo_root).resolve().anchor or "/"))
    freq = psutil.cpu_freq()
    gpu = gpu_info()
    notes = []
    if not gpu["available"]:
        notes.append(f"GPU: {gpu['reason']}")
    tinfo = torch_info()
    if not tinfo["installed"]:
        notes.append("PyTorch not installed: GPU memory/timing hooks are inactive (expected in Phase 0).")
    return {
        "collected_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(),
               "platform": platform.platform(), "machine": platform.machine()},
        "in_container": Path("/.dockerenv").exists(),
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation(),
                   "executable": sys.executable, "in_virtualenv": sys.prefix != sys.base_prefix},
        "cpu": {"name": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": psutil.cpu_count(logical=True),
                "max_freq_mhz": freq.max if freq else None,
                "note": "max_freq_mhz is the OS-reported base/max value, not the turbo clock"},
        "memory": {"total_bytes": int(vm.total), "available_bytes": int(vm.available)},
        "disk": {"path": str(Path(repo_root).resolve().anchor), "total_bytes": int(du.total),
                 "free_bytes": int(du.free)},
        "gpu": gpu,
        "cuda_toolkit_nvcc": nvcc_version(),
        "torch": tinfo,
        "packages": package_versions(),
        "tools": tool_versions(),
        "git_commit": git_commit(repo_root),
        "env": {k: os.environ.get(k) for k in ("CUDA_PATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                               "OPENBLAS_NUM_THREADS") if os.environ.get(k)},
        "notes": notes,
    }


def _os_label(os_info: dict[str, Any]) -> str:
    """platform.platform() reports Windows 11 as 'Windows-10'; builds >= 22000 are Windows 11."""
    label = os_info["platform"]
    if os_info["system"] == "Windows":
        try:
            build = int(os_info["version"].split(".")[2])
        except (IndexError, ValueError):
            return label
        if build >= 22000:
            label += f" (Windows 11, build {build})"
    return label


def format_markdown(info: dict[str, Any]) -> str:
    gib = 1024 ** 3
    g = info["gpu"]
    lines = [
        "# Environment report",
        "",
        f"Collected (UTC): {info['collected_utc']} by `scripts/inspect_environment.py`.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| OS | {_os_label(info['os'])} |",
        f"| Container | {info['in_container']} |",
        f"| CPU | {info['cpu']['name']} ({info['cpu']['physical_cores']} physical / "
        f"{info['cpu']['logical_cores']} logical cores) |",
        f"| RAM | {info['memory']['total_bytes'] / gib:.1f} GiB total, "
        f"{info['memory']['available_bytes'] / gib:.1f} GiB available at collection time |",
        f"| Disk ({info['disk']['path']}) | {info['disk']['free_bytes'] / gib:.0f} GiB free of "
        f"{info['disk']['total_bytes'] / gib:.0f} GiB |",
    ]
    if g["available"]:
        for i, d in enumerate(g["gpus"]):
            lines.append(f"| GPU {i} | {d['name']}, {d['memory_total_mib']:.0f} MiB, driver {d['driver_version']}, "
                         f"compute capability {d['compute_capability']}, power limit "
                         f"{str(d['power_limit_w']) + ' W' if d['power_limit_w'] else 'not reported by nvidia-smi'} |")
        lines.append(f"| Max CUDA version supported by driver | {g['driver_max_cuda_version']} |")
    else:
        lines.append(f"| GPU | not detected: {g['reason']} |")
    lines += [
        f"| CUDA toolkit (nvcc on PATH) | {info['cuda_toolkit_nvcc'] or 'not found'} |",
        f"| Python | {info['python']['version']} ({info['python']['executable']}) |",
        f"| PyTorch | {info['torch'].get('version', 'not installed')} |",
        "",
        "## Python packages",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v or 'not installed'} |" for k, v in info["packages"].items()]
    lines += ["", "## External tools", "", "| Tool | Found | Detail |", "|---|---|---|"]
    for k, v in info["tools"].items():
        detail = v.get("version") or v.get("path") or ""
        if isinstance(detail, list):
            detail = detail[0] if detail else ""
        lines.append(f"| {k} | {'yes' if v['found'] else 'no'} | {detail} |")
    if info["notes"]:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in info["notes"]]
    return "\n".join(lines) + "\n"
