"""Training loop for stereo networks, with validation-based checkpoint selection and MLflow.

The loop follows RAFT-Stereo's ``train_stereo.py`` (pinned commit) where it applies:
AdamW (``eps = 1e-8``), ``OneCycleLR(max_lr=lr, total_steps=num_steps + 100,
pct_start=0.01, cycle_momentum=False, anneal_strategy='linear')``, gradient clipping at
norm 1.0, ``GradScaler`` with mixed precision, batch-norm layers frozen
(``model.freeze_bn()``), and :func:`mv3d.neural.training.losses.sequence_loss`.

Differences, by design: validation on our validation split every ``val_every`` steps
(the authors validate on FlyingThings every 10 000 steps), the best checkpoint by
validation EPE is kept (``best.pth``) besides the last one (``last.pth``, used to
resume), and optional freezing of parameter groups (``freeze``: names of top-level
sub-modules, e.g. ``["fnet"]`` for RAFT-Stereo's feature encoder).

Everything measured is logged to MLflow (if installed) and to ``history.json``.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from mv3d.neural.training import checkpoint as ckpt
from mv3d.neural.training.losses import disparity_metrics, sequence_loss, valid_mask


@dataclass
class TrainConfig:
    name: str
    num_steps: int = 1000
    batch_size: int = 2
    lr: float = 2e-5
    weight_decay: float = 1e-5
    train_iters: int = 22
    valid_iters: int = 32
    loss_gamma: float = 0.9
    max_disp: float = 700.0
    clip_grad: float = 1.0
    mixed_precision: bool = True
    freeze: list[str] = field(default_factory=list)
    freeze_bn: bool = True
    val_every: int = 250
    val_limit: int | None = None
    log_every: int = 10
    seed: int = 1234
    num_workers: int = 4


def _forward_train(model, L, R, iters, sign):
    out = model(L, R, iters=iters)
    return [sign * p for p in out]


@torch.no_grad()
def validate(model, dataset, iters: int, sign: float, device, mixed_precision: bool, max_disp: float = 700.0,
             depth_relative: bool = True) -> dict[str, float]:
    """Full-resolution validation (padding to a multiple of 32). Pooled over all valid pixels."""
    from mv3d.neural.stereo.preprocessing import Padder

    model.eval()
    if hasattr(model, "args"):
        model.args.mixed_precision = mixed_precision
    errs, rel = [], []
    for i in range(len(dataset)):
        it = dataset[i]
        L, R = it["left"][None].to(device), it["right"][None].to(device)
        pad = Padder(L.shape, 32)
        Lp, Rp = pad(L, R)
        _, d = model(Lp, Rp, iters=iters, test_mode=True)
        d = sign * pad.unpad(d.float())[0, 0].cpu()
        g, v = it["disp"][0], it["valid"][0]
        m = valid_mask(g, v, max_disp)
        errs.append((d - g).abs()[m])
        if depth_relative:
            # |Z - Z_gt| / Z_gt = |fB/d - fB/g| / (fB/g) = |g/d - 1|
            dd = d[m].clamp(min=1e-3)
            rel.append((g[m] / dd - 1).abs())
    e = torch.cat(errs)
    out = {"val_epe": e.mean().item(), "val_bad1": (e > 1).float().mean().item(),
           "val_bad2": (e > 2).float().mean().item(), "val_bad3": (e > 3).float().mean().item()}
    if rel:
        out["val_depth_absrel"] = torch.cat(rel).mean().item()
    return out


def train(model: torch.nn.Module, train_set, val_set, cfg: TrainConfig, out_dir: str | Path, sign: float = -1.0,
          device: str = "cuda", resume: bool = False, mlflow_tracking: str | None = None,
          mlflow_experiment: str = "phase6_stereo", run_params: dict[str, Any] | None = None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(device)
    model.to(device)
    for name in cfg.freeze:
        for p in getattr(model, name).parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, cfg.num_steps + 100, pct_start=0.01,
                                                cycle_momentum=False, anneal_strategy="linear")
    use_amp = cfg.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if hasattr(model, "args"):
        model.args.mixed_precision = use_amp
    step = 0
    history: dict[str, list] = {"train": [], "val": []}
    if resume and (out / "last.pth").exists():
        st = ckpt.load(out / "last.pth", model, opt, sched, scaler, map_location=device)
        step = st["step"]
        history = st["meta"].get("history", history)
    best = min((v["val_epe"] for v in history["val"]), default=math.inf)

    mlf = None
    if mlflow_tracking is not None:
        import mlflow  # noqa: PLC0415

        mlflow.set_tracking_uri(mlflow_tracking)
        mlflow.set_experiment(mlflow_experiment)
        run_id = (out / "mlflow_run_id.txt").read_text().strip() if resume and (out / "mlflow_run_id.txt").exists() else None
        mlf = mlflow.start_run(run_id=run_id, run_name=cfg.name)
        (out / "mlflow_run_id.txt").write_text(mlf.info.run_id)
        if run_id is None:
            mlflow.log_params({**{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                                  for k, v in asdict(cfg).items()},
                               "params_total": n_total, "params_trainable": n_train,
                               "params_frozen": n_total - n_train, **(run_params or {})})

    def log(metrics, s):
        if mlf is not None:
            import mlflow  # noqa: PLC0415

            mlflow.log_metrics(metrics, step=s)

    def do_val(s):
        nonlocal best
        t = time.perf_counter()
        v = validate(model, val_set, cfg.valid_iters, sign, device, use_amp, cfg.max_disp)
        v["val_time_s"] = time.perf_counter() - t
        v["step"] = s
        history["val"].append(v)
        log({k: x for k, x in v.items() if k != "step"}, s)
        if v["val_epe"] < best:
            best = v["val_epe"]
            ckpt.save(out / "best.pth", model, step=s, meta={"val": v, "config": asdict(cfg)})
        print(f"  [{cfg.name}] step {s}: val EPE {v['val_epe']:.4f} bad1 {v['val_bad1']:.4f} "
              f"({v['val_time_s']:.0f} s)", flush=True)
        model.train()
        if cfg.freeze_bn and hasattr(model, "freeze_bn"):
            model.freeze_bn()

    if step == 0 and not history["val"]:
        do_val(0)  # the starting point (pretrained or random weights)
    model.train()
    if cfg.freeze_bn and hasattr(model, "freeze_bn"):
        model.freeze_bn()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    epoch = step // max(1, len(train_set) // cfg.batch_size)
    acc: dict[str, list] = {}
    while step < cfg.num_steps:
        train_set.set_epoch(epoch)
        g = torch.Generator().manual_seed(cfg.seed + epoch)
        loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, generator=g, drop_last=True,
                            num_workers=cfg.num_workers, pin_memory=True, persistent_workers=False)
        for batch in loader:
            if step >= cfg.num_steps:
                break
            L, R = batch["left"].to(device, non_blocking=True), batch["right"].to(device, non_blocking=True)
            D, V = batch["disp"].to(device), batch["valid"].to(device)
            opt.zero_grad(set_to_none=True)
            preds = _forward_train(model, L, R, cfg.train_iters, sign)
            loss, met = sequence_loss(preds, D, V, cfg.loss_gamma, cfg.max_disp)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
            scaler.step(opt)
            sched.step()
            scaler.update()
            step += 1
            for k, x in (met | {"loss": loss.item(), "grad_norm": float(gn)}).items():
                acc.setdefault(k, []).append(x)
            if step % cfg.log_every == 0:
                rec = {f"train_{k}": float(np.mean(v)) for k, v in acc.items()}
                rec |= {"lr": sched.get_last_lr()[0], "elapsed_s": time.perf_counter() - t0}
                if device.type == "cuda":
                    rec["gpu_peak_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
                history["train"].append(rec | {"step": step})
                log(rec, step)
                acc = {}
            if step % cfg.val_every == 0 or step == cfg.num_steps:
                do_val(step)
                ckpt.save(out / "last.pth", model, opt, sched, scaler, step,
                          meta={"history": history, "config": asdict(cfg)})
        epoch += 1
    elapsed = time.perf_counter() - t0
    summary = {"name": cfg.name, "steps": step, "train_time_s": elapsed, "best_val_epe": best,
               "params_total": n_total, "params_trainable": n_train, "params_frozen": n_total - n_train,
               "gpu_peak_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
               "best_checkpoint": str(out / "best.pth"), "last_checkpoint": str(out / "last.pth")}
    (out / "history.json").write_text(json.dumps({"summary": summary, "history": history}, indent=1))
    if mlf is not None:
        import mlflow  # noqa: PLC0415

        mlflow.log_metrics({"train_time_s": elapsed, "best_val_epe": best})
        mlflow.set_tag("best_checkpoint", summary["best_checkpoint"])
        mlflow.log_artifact(str(out / "history.json"))
        mlflow.end_run()
    return summary
