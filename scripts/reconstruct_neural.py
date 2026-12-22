"""Dense multi-view reconstruction from learned two-view depth maps (thin entry point; the
brief's ``reconstruct_neural``).

All logic lives in ``experiments/phase6_reconstruction.py``: rectified neighbour pairs ->
RAFT-Stereo (or classical SGM) disparity -> depth in the reference view -> Phase 4 fusion.
This is *not* an end-to-end learned MVS model. Arguments are passed through.
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "experiments" / "phase6_reconstruction.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
