# app

The desktop application (Phase 6.5, "Multi-View 3D Reconstruction Lab") is the Python package
[`src/mv3d/app`](../src/mv3d/app): `results/` (Qt-free result loading), `live/` (Qt-free jobs that call
the project's algorithms), `gui/` (PySide6 interface).

```bash
pip install -r requirements/gui-py311.txt     # PySide6, PyVista, VTK (optional extra "gui")
python -m mv3d.app                             # demo mode (cached results, no GPU)
python -m mv3d.app --mode live                 # live mode (runs the algorithms; learned methods need the neural extras)
```

Details: [`docs/phase6_5_report.md`](../docs/phase6_5_report.md).
