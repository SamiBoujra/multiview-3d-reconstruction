"""Multi-View 3D Reconstruction Lab (Phase 6.5): presentation layer over the Phase 0-6 code and results.

Subpackages:

* :mod:`mv3d.app.results` - Qt-free loading of the demo bundle (saved Phase 1-6 results with provenance),
  method/metric catalogue and table builders. Testable without any GUI dependency.
* :mod:`mv3d.app.live` - Qt-free computation jobs that call the existing scientific modules (camera
  geometry, matching, SfM, stereo, fusion). They run in a worker process, never in the GUI thread.
* :mod:`mv3d.app.gui` - the PySide6 application (optional dependencies: ``pip install -e .[gui]``).

Launch: ``python -m mv3d.app`` (demo mode, cached results) or ``python -m mv3d.app --mode live``.
No algorithm is reimplemented here; the application only calls ``mv3d`` and the experiment scripts.
"""
