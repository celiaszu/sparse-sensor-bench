"""Train and evaluate one baseline run under the protocol. Needs PyTorch.

One run = one system, one sensor setting, one sensor layout seed and one training seed.
`run()` trains on the train split, picks the epoch with the lowest validation relative L2,
scores that model on the test split and writes everything needed to report it to
<out_dir>/results.json (metrics, settings, cost, hardware). `ssbench.metrics.summarize_runs`
combines the results of several runs.

The same code runs on CPU and GPU; `device="auto"` picks CUDA when available.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .baselines.unet import UNetForecaster
from .cost import count_parameters, time_inference
from .forecast import GRID_FACTOR, HORIZON, LOOKBACK, load_split
from .metrics import ErrorAccumulator
from .sensors import SensorConfig
from .torch_dataset import TorchForecastDataset


@dataclass
class RunConfig:
    system: str = "swe"
    sensors: SensorConfig = field(default_factory=SensorConfig)
    train_seed: int = 0
    use_sensors: bool = True
    grid_factor: int = GRID_FACTOR  # 1 = exact grid input (reference only)
    width: int = 32
    depth: int = 3
    epochs: int = 20
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    # Limits for quick checks; None means the full split. Results with limits set are not
    # protocol results, and results.json records them.
    max_train_examples: int | None = None
    max_eval_examples: int | None = None
    num_workers: int = 0
    device: str = "auto"
    data_dir: str = "data"
    split_dir: str = "splits"
    out_dir: str = "results/run"
    lookback: int = LOOKBACK
    horizon: int = HORIZON


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _subset(ds, limit: int | None, seed: int):
    if limit is None or limit >= len(ds):
        return ds
    idx = np.sort(np.random.default_rng(seed).choice(len(ds), size=limit, replace=False))
    return Subset(ds, idx.tolist())


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def score(model, loader, device, scale) -> dict:
    model.eval()
    acc = ErrorAccumulator(scale=scale)
    for batch in loader:
        pred = model(_to_device(batch, device))
        acc.add(pred.float().cpu().numpy(), batch["target"].numpy())
    return acc.result()


def hardware_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def run(cfg: RunConfig, log=print) -> dict:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.train_seed)
    np.random.seed(cfg.train_seed)
    device = pick_device(cfg.device)

    splits = {s: load_split(cfg.system, s, cfg.sensors, data_dir=cfg.data_dir, split_dir=cfg.split_dir,
                            lookback=cfg.lookback, horizon=cfg.horizon, grid_factor=cfg.grid_factor)
              for s in ("train", "val", "test")}
    train_base, scale = splits["train"], splits["train"].scale
    train_ds = TorchForecastDataset(train_base)
    loaders = {
        # workers are recreated every epoch (persistent_workers=False), so they pick up set_epoch
        "train": DataLoader(_subset(train_ds, cfg.max_train_examples, cfg.train_seed), batch_size=cfg.batch_size,
                            shuffle=True, num_workers=cfg.num_workers, drop_last=True,
                            generator=torch.Generator().manual_seed(cfg.train_seed)),
        **{s: DataLoader(_subset(TorchForecastDataset(splits[s]), cfg.max_eval_examples, 0),
                         batch_size=cfg.batch_size, num_workers=cfg.num_workers) for s in ("val", "test")},
    }

    ex = train_base[0]
    model = UNetForecaster(cfg.lookback, cfg.horizon, ex["target"].shape[-1], scale,
                           n_sensor_times=len(ex["sensor_times"]), use_sensors=cfg.use_sensors,
                           width=cfg.width, depth=cfg.depth, grid_factor=cfg.grid_factor).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(steps, 1), pct_start=0.1)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)

    log(f"{cfg.system}: {len(loaders['train'].dataset)} train / {len(loaders['val'].dataset)} val / "
        f"{len(loaders['test'].dataset)} test examples, {count_parameters(model):,} parameters, device {device}")
    history, best = [], (float("inf"), -1)
    start = time.time()
    for epoch in range(cfg.epochs):
        train_base.set_epoch(epoch)
        model.train()
        t0, losses = time.time(), []
        for batch in loaders["train"]:
            batch = _to_device(batch, device)
            pred = model(batch)
            # MSE in units of the dataset scale, so channels count equally
            loss = (((pred - batch["target"]) / scale_t) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        val = score(model, loaders["val"], device, scale)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rel_l2": val["rel_l2"],
                        "val_scaled_rmse": val["scaled_rmse"], "seconds": time.time() - t0})
        log(f"  epoch {epoch + 1}/{cfg.epochs}  loss {history[-1]['train_loss']:.4f}  "
            f"val rel_l2 {val['rel_l2']:.4f}  ({history[-1]['seconds']:.0f} s)")
        if val["rel_l2"] < best[0]:
            best = (val["rel_l2"], epoch)
            torch.save(model.state_dict(), out_dir / "best.pt")
    train_seconds = time.time() - start

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    test = score(model, loaders["test"], device, scale)
    example = _to_device(next(iter(DataLoader(TorchForecastDataset(splits["test"]), batch_size=1))), device)
    cost = {"parameters": count_parameters(model), **time_inference(model, example)}

    limited = cfg.max_train_examples is not None or cfg.max_eval_examples is not None
    result = {
        "model": "unet" + ("+sensors" if cfg.use_sensors else ""),
        "system": cfg.system,
        "train_seed": cfg.train_seed,
        "layout_seed": cfg.sensors.seed,
        "grid_factor": cfg.grid_factor,
        "protocol_run": not limited and cfg.grid_factor == GRID_FACTOR,
        "rel_l2": test["rel_l2"],
        "scaled_rmse": test["scaled_rmse"],
        "test": test,
        "best_epoch": best[1],
        "history": history,
        "train_seconds": train_seconds,
        "cost": cost,
        "hardware": hardware_info(device),
        "config": {**asdict(cfg), "sensors": asdict(cfg.sensors)},
        "dataset": {s: {k: v for k, v in splits[s].describe().items() if k != "t0s"} for s in splits},
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    log(f"test rel_l2 {test['rel_l2']:.4f}  scaled_rmse {test['scaled_rmse']:.3f}  "
        f"(best epoch {best[1] + 1}) -> {out_dir / 'results.json'}")
    return result
