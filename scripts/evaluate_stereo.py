"""Evaluate classical and learned stereo (thin entry point; the brief's ``evaluate_stereo``).

All logic lives in ``experiments/phase6_stereo.py`` (accuracy on the synthetic splits, Middlebury,
robustness, timing). Arguments are passed through, e.g.
    python scripts/evaluate_stereo.py --only accuracy --methods learned
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "experiments" / "phase6_stereo.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
