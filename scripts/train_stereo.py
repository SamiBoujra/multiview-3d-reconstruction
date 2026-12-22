"""Fine-tune RAFT-Stereo or train the small stereo network on the synthetic stereo dataset.

Each run writes ``<out_root>/<run>/{best.pth, last.pth, history.json, mlflow_run_id.txt}``
and logs parameters, losses, validation metrics, GPU memory and timing to MLflow
(sqlite store, see ``configs/training.yaml``).

Usage (repository root):
    python scripts/train_stereo.py --run raft_ft_full                # train
    python scripts/train_stereo.py --run raft_ft_full --resume       # continue from last.pth
    python scripts/train_stereo.py --run raft_ft_full --smoke        # 20-step pipeline check
    mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db # browse runs
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mv3d.core.config import load_config  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def build_model(spec: dict):
    if spec["model"] == "raft_stereo":
        from mv3d.neural.stereo import raft_stereo as rs

        return rs.load(spec["init"]), -1.0
    if spec["model"] == "tiny":
        import torch

        from mv3d.neural.stereo.tiny import TinyStereo

        torch.manual_seed(int(spec.get("seed", 1234)))
        return TinyStereo(), 1.0
    raise ValueError(spec["model"])


def mlflow_uri(cfg) -> str:
    import mlflow

    db = REPO_ROOT / cfg["mlflow"]["tracking_uri"]
    db.parent.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + db.as_posix()
    mlflow.set_tracking_uri(uri)
    name = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        art = REPO_ROOT / cfg["mlflow"]["artifacts"]
        art.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(name, artifact_location=art.as_uri())
    return uri


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "training.yaml"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dataset", default=None, help="override the dataset folder")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    from mv3d.neural.training.augmentations import AugmentConfig
    from mv3d.neural.training.dataset import StereoDataset, read_manifest
    from mv3d.neural.training.trainer import TrainConfig, train

    cfg = load_config(args.config)
    spec = cfg["common"] | cfg["runs"][args.run]
    if args.smoke:
        spec |= cfg["smoke"]
    name = args.run + ("_smoke" if args.smoke else "")
    root = REPO_ROOT / (args.dataset or cfg["dataset"])
    out = Path(args.out_root or (REPO_ROOT / cfg["out_root"])) / name
    aug = AugmentConfig(crop=tuple(spec["crop"]), log2_scale=tuple(spec["log2_scale"]))
    train_set = StereoDataset(root, "train", aug, seed=int(spec["seed"]))
    val_set = StereoDataset(root, "val", None, limit=spec.get("val_limit"))
    model, sign = build_model(spec)
    tc = TrainConfig(name=name, num_steps=int(spec["num_steps"]), batch_size=int(spec["batch_size"]),
                     lr=float(spec["lr"]), weight_decay=float(spec["weight_decay"]),
                     train_iters=int(spec["train_iters"]), valid_iters=int(spec["valid_iters"]),
                     loss_gamma=float(spec["loss_gamma"]), clip_grad=float(spec["clip_grad"]),
                     mixed_precision=bool(spec["mixed_precision"]), freeze=list(spec.get("freeze", [])),
                     freeze_bn=bool(spec["freeze_bn"]), val_every=int(spec["val_every"]),
                     val_limit=spec.get("val_limit"), seed=int(spec["seed"]), num_workers=int(spec["num_workers"]))
    man = read_manifest(root)
    params = {"model": spec["model"], "init_checkpoint": spec["init"], "git_commit": git_commit(),
              "dataset": str(root.relative_to(REPO_ROOT)) if root.is_relative_to(REPO_ROOT) else str(root),
              "dataset_generator_version": man["generator_version"], "dataset_git_commit": man["git_commit"],
              "dataset_pairs_train": len(train_set), "dataset_pairs_val": len(val_set),
              "crop": json.dumps(spec["crop"]), "log2_scale": json.dumps(spec["log2_scale"])}
    if spec["model"] == "raft_stereo":
        from mv3d.neural.stereo.raft_stereo import PINNED_COMMIT

        params["raft_stereo_commit"] = PINNED_COMMIT
    uri = None if args.no_mlflow else mlflow_uri(cfg)
    summary = train(model, train_set, val_set, tc, out, sign=sign, resume=args.resume, mlflow_tracking=uri,
                    mlflow_experiment=cfg["mlflow"]["experiment"], run_params=params)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
