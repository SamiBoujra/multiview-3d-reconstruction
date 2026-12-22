"""Launch the Multi-View 3D Reconstruction Lab.

    python -m mv3d.app                      # demo mode: cached results from the demo bundle (no GPU needed)
    python -m mv3d.app --mode live          # live mode: also runs the algorithms and networks
    python -m mv3d.app --bundle PATH        # a bundle elsewhere (default: demo/bundle or $MV3D_DEMO_BUNDLE)
    python -m mv3d.app --screenshots DIR    # render every page to DIR/*.png and exit (README assets)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mv3d.app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("demo", "live"), default="demo")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--tab", type=int, default=1, help="page to open first (1-9)")
    ap.add_argument("--screenshots", default=None, help="save a PNG of every page to this folder, then exit")
    ap.add_argument("--size", default="1600x960", help="window size WxH (screenshots)")
    args = ap.parse_args(argv)
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("PySide6 is not installed. Install the GUI extra:  pip install -e .[gui]", file=sys.stderr)
        return 2
    from mv3d.app.results.bundle import BundleError, DemoBundle, locate_bundle

    from .gui import style
    from .gui.base import LabContext
    from .gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Multi-View 3D Reconstruction Lab")
    app.setStyle("Fusion")
    app.setStyleSheet(style.QSS)
    style.apply_matplotlib()
    path = locate_bundle(args.bundle)
    bundle = None
    if path is not None:
        try:
            bundle = DemoBundle(path)
        except BundleError as exc:
            print(f"demo bundle unusable: {exc}", file=sys.stderr)
    if bundle is None:
        print("No demo bundle found: cached views will be empty. Build it with python scripts/build_demo_bundle.py "
              "or download it (see README).", file=sys.stderr)
    win = MainWindow(LabContext(bundle, args.mode))
    w, h = (int(x) for x in args.size.lower().split("x"))
    win.resize(w, h)
    win.nav.setCurrentRow(max(0, min(8, args.tab - 1)))
    win.show()
    if args.screenshots:
        from .gui.screenshots import capture_all

        capture_all(app, win, Path(args.screenshots))
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
