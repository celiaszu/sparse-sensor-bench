"""Error metrics and run summaries.

Arrays have shape (..., horizon, H, W, C): any number of leading batch axes, then the
forecast horizon, the grid and the channels. Each metric is computed per channel and then
averaged over channels, so every channel counts equally whatever its magnitude.

relative_l2   ||pred - target|| / ||target|| per example (primary metric; the nRMSE that
              PDEBench reports). Divides by the size of the whole field, mean included, so
              fields with a large mean (shallow-water height ~1.03) give small values.
scaled_rmse   RMSE / dataset channel std (secondary metric). Uses the split file's
              noise_scale, so 1.0 means an error as large as the field's typical variation,
              independent of its mean.

Pass per_lead=True to get one value per horizon step instead of one per example.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

import numpy as np


def _check(pred, target) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")
    if pred.ndim < 4:
        raise ValueError("arrays must have shape (..., horizon, H, W, C)")
    return pred, target


def relative_l2(pred, target, *, per_lead: bool = False, eps: float = 1e-12) -> np.ndarray:
    """Relative L2 error, mean over channels.

    Returns shape (...,) or, with per_lead, (..., horizon). Raises if a target norm is ~0,
    where the ratio has no meaning.
    """
    pred, target = _check(pred, target)
    axes = (-3, -2) if per_lead else (-4, -3, -2)
    err = np.sqrt(np.sum((pred - target) ** 2, axis=axes))
    ref = np.sqrt(np.sum(target ** 2, axis=axes))
    if np.any(ref < eps):
        raise ValueError("target norm is ~0 for some example/channel; relative L2 is undefined")
    return (err / ref).mean(axis=-1)


def scaled_rmse(pred, target, scale, *, per_lead: bool = False) -> np.ndarray:
    """RMSE divided by the per-channel `scale`, mean over channels.

    Returns shape (...,) or, with per_lead, (..., horizon).
    """
    pred, target = _check(pred, target)
    scale = np.broadcast_to(np.asarray(scale, dtype=np.float64), (pred.shape[-1],))
    if np.any(scale <= 0):
        raise ValueError("scale must be positive")
    axes = (-3, -2) if per_lead else (-4, -3, -2)
    rmse = np.sqrt(np.mean((pred - target) ** 2, axis=axes))
    return (rmse / scale).mean(axis=-1)


class ErrorAccumulator:
    """Collects per-example errors over an evaluation split.

        acc = ErrorAccumulator(scale=test.scale)
        for batch ...: acc.add(pred, target)
        acc.result()  # {"rel_l2": ..., "scaled_rmse": ..., "rel_l2_by_lead": [...], ...}
    """

    def __init__(self, scale=None):
        self.scale = scale
        self._rel, self._rel_lead, self._srmse, self._srmse_lead = [], [], [], []

    def add(self, pred, target) -> None:
        pred, target = _check(pred, target)
        if pred.ndim == 4:  # a single example
            pred, target = pred[None], target[None]
        self._rel.append(relative_l2(pred, target).reshape(-1))
        self._rel_lead.append(relative_l2(pred, target, per_lead=True).reshape(-1, pred.shape[-4]))
        if self.scale is not None:
            self._srmse.append(scaled_rmse(pred, target, self.scale).reshape(-1))
            self._srmse_lead.append(scaled_rmse(pred, target, self.scale, per_lead=True)
                                    .reshape(-1, pred.shape[-4]))

    def __len__(self) -> int:
        return int(sum(len(r) for r in self._rel))

    def per_example(self) -> dict[str, np.ndarray]:
        out = {"rel_l2": np.concatenate(self._rel)}
        if self._srmse:
            out["scaled_rmse"] = np.concatenate(self._srmse)
        return out

    def result(self) -> dict:
        if not self._rel:
            raise ValueError("no examples added")
        out = {
            "n_examples": len(self),
            "rel_l2": float(np.concatenate(self._rel).mean()),
            "rel_l2_by_lead": np.concatenate(self._rel_lead).mean(axis=0).tolist(),
        }
        if self._srmse:
            out["scaled_rmse"] = float(np.concatenate(self._srmse).mean())
            out["scaled_rmse_by_lead"] = np.concatenate(self._srmse_lead).mean(axis=0).tolist()
        return out


def evaluate(predict: Callable[[dict], np.ndarray], dataset, batch_size: int = 32) -> dict:
    """Run `predict` over every example of `dataset` and return `ErrorAccumulator.result()`.

    `predict` receives a batch: a dict with the dataset's keys, each value stacked along a new
    first axis, and returns predictions shaped like batch["target"]. Works with any model;
    wrap a PyTorch model to convert arrays to and from tensors.
    """
    acc = ErrorAccumulator(scale=getattr(dataset, "scale", None))
    for start in range(0, len(dataset), batch_size):
        items = [dataset[k] for k in range(start, min(start + batch_size, len(dataset)))]
        batch = {key: np.stack([np.asarray(it[key]) for it in items]) for key in items[0]}
        acc.add(predict(batch), batch["target"])
    return acc.result()


# --------------------------------------------------------------------------- across runs
def summarize_runs(runs: Iterable[dict], key: str = "rel_l2", min_train_seeds: int = 3,
                   min_layouts: int = 3) -> dict:
    """Mean and standard deviation of `key` over runs, as the protocol reports them.

    Each run is a dict with "train_seed", "layout_seed" and the metric `key`. Every
    (train_seed, layout_seed) pair must appear once. The standard deviation is the sample
    std (ddof=1) over all runs. Also returned: the std of the per-layout means (how much
    the sensor layout matters) and of the per-seed means (how much training randomness
    matters), and whether the runs meet the protocol minimum of 3 seeds x 3 layouts.
    """
    runs = list(runs)
    if not runs:
        raise ValueError("no runs")
    cells = {}
    for r in runs:
        cell = (r["train_seed"], r["layout_seed"])
        if cell in cells:
            raise ValueError(f"duplicate run for train_seed={cell[0]}, layout_seed={cell[1]}")
        cells[cell] = float(r[key])
    seeds = sorted({c[0] for c in cells})
    layouts = sorted({c[1] for c in cells})
    missing = [(s, l) for s in seeds for l in layouts if (s, l) not in cells]
    if missing:
        raise ValueError(f"incomplete grid of runs; missing (train_seed, layout_seed): {missing}")

    values = np.array(list(cells.values()))
    by_layout, by_seed = defaultdict(list), defaultdict(list)
    for (s, l), v in cells.items():
        by_layout[l].append(v)
        by_seed[s].append(v)

    def sd(x):
        return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")

    return {
        "metric": key,
        "mean": float(values.mean()),
        "std": sd(values),
        "n_runs": len(values),
        "train_seeds": seeds,
        "layout_seeds": layouts,
        "std_across_layouts": sd([np.mean(v) for v in by_layout.values()]),
        "std_across_seeds": sd([np.mean(v) for v in by_seed.values()]),
        "meets_protocol": len(seeds) >= min_train_seeds and len(layouts) >= min_layouts,
    }


def format_mean_std(summary: dict, digits: int = 4) -> str:
    """'0.0123 ± 0.0004 (n=9)' from a summarize_runs result."""
    return f"{summary['mean']:.{digits}f} ± {summary['std']:.{digits}f} (n={summary['n_runs']})"
