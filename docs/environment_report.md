# Environment report

Collected (UTC): 2026-12-10T11:27:57+00:00 by `scripts/inspect_environment.py`.

| Item | Value |
|---|---|
| OS | Windows-10-10.0.26300-SP0 (Windows 11, build 26300) |
| Container | False |
| CPU | 13th Gen Intel(R) Core(TM) i7-13650HX (14 physical / 20 logical cores) |
| RAM | 31.7 GiB total, 8.1 GiB available at collection time |
| Disk (C:\) | 41 GiB free of 476 GiB |
| GPU 0 | NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, driver 617.71, compute capability 12.0, power limit not reported by nvidia-smi |
| Max CUDA version supported by driver | 13.4 |
| CUDA toolkit (nvcc on PATH) | 13.1 |
| Python | 3.11.9 (C:\Users\pc\Downloads\multiview-3d-reconstruction\.venv\Scripts\python.exe) |
| PyTorch | not installed |

## Python packages

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| opencv-python-headless | 5.1.0.95 |
| opencv-python | not installed |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.4 |
| pytest | 9.2.0 |
| psutil | 7.2.2 |
| open3d | not installed |
| torch | not installed |
| pyvista | not installed |
| PySide6 | not installed |
| plotly | not installed |

## External tools

| Tool | Found | Detail |
|---|---|---|
| git | yes | git version 2.53.0.windows.1 |
| colmap | no |  |
| blender | no |  |
| nvidia-smi | yes | C:\Windows\system32\nvidia-smi.EXE |
| nvcc | yes | 13.1 |
| docker | no |  |
| conda | no |  |
| uv | no |  |

## Notes

- PyTorch not installed: GPU memory/timing hooks are inactive (expected in Phase 0).
