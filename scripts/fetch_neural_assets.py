"""Fetch the third-party code and weights used by Phase 6 into ``third_party/`` (git-ignored).

* RAFT-Stereo (MIT licence) - https://github.com/princeton-vl/RAFT-Stereo at a pinned commit,
  and the authors' checkpoint archive (``download_models.sh``: one Dropbox zip, 201.8 MB,
  five checkpoints) unpacked into ``third_party/raft_models``;
* LightGlue (Apache-2.0) - https://github.com/cvg/LightGlue at a pinned commit, installed
  with ``pip install --no-deps`` (its requirement ``opencv-python`` would replace this
  project's pinned ``opencv-python-headless``; the ``cv2`` module of the headless build is
  used instead). LightGlue downloads its weights (SuperPoint, SuperPoint-LightGlue,
  SIFT-LightGlue; GitHub releases ``v0.1_arxiv``) to the PyTorch hub cache on first use.
  **SuperPoint's weights and inference file are licensed by Magic Leap for academic or
  non-profit non-commercial research use only.**

Nothing is downloaded unless this script is run. Usage (repository root):
    python scripts/fetch_neural_assets.py [--no-models] [--no-install]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
THIRD = REPO_ROOT / "third_party"
REPOS = {
    "RAFT-Stereo": ("https://github.com/princeton-vl/RAFT-Stereo.git", "6e93ed2169bd858dbb43033988563f3b0bb49506"),
    "LightGlue": ("https://github.com/cvg/LightGlue.git", "5a650c444718caffc2669dc0094cde908f42dd73"),
}
RAFT_MODELS_URL = ("https://www.dropbox.com/scl/fi/5khx1bhz84dapi8vtwapg/models.zip"
                   "?rlkey=ggddrn1du1iiq6mgc2dsdpmwi&dl=1")
RAFT_MODELS_SHA256_PREFIX = "95c5dbbbbb6dd49e"  # of the archive fetched on 2026-12-20
RAFT_MODEL_FILES = ["raftstereo-sceneflow.pth", "raftstereo-middlebury.pth", "raftstereo-eth3d.pth",
                    "raftstereo-realtime.pth", "iraftstereo_rvc.pth"]


def run(cmd, cwd=None):
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def clone(name, url, commit):
    d = THIRD / name
    if not d.exists():
        run(["git", "init", "-q", str(d)])
        run(["git", "remote", "add", "origin", url], cwd=d)
    run(["git", "fetch", "-q", "--depth", "1", "origin", commit], cwd=d)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=d)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=d, capture_output=True, text=True).stdout.strip()
    if head != commit:
        raise RuntimeError(f"{name}: at {head}, expected {commit}")


def fetch_models():
    out = THIRD / "raft_models"
    if all((out / f).exists() for f in RAFT_MODEL_FILES):
        print("RAFT-Stereo checkpoints present")
        return
    out.mkdir(parents=True, exist_ok=True)
    z = out / "models.zip"
    print(f"downloading {RAFT_MODELS_URL} (about 202 MB)")
    urllib.request.urlretrieve(RAFT_MODELS_URL, z)
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    if not sha.startswith(RAFT_MODELS_SHA256_PREFIX):
        print(f"warning: archive sha256 {sha[:16]} differs from the one used in Phase 6 ({RAFT_MODELS_SHA256_PREFIX})")
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if n in RAFT_MODEL_FILES:
                f.extract(n, out)
    z.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-models", action="store_true")
    ap.add_argument("--no-install", action="store_true")
    args = ap.parse_args(argv)
    THIRD.mkdir(exist_ok=True)
    for name, (url, commit) in REPOS.items():
        clone(name, url, commit)
    if not args.no_models:
        fetch_models()
    if not args.no_install:
        run([sys.executable, "-m", "pip", "install", "--no-deps", str(THIRD / "LightGlue")])
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
