"""Forecasting examples: trajectory splits and the windowed dataset models train and test on.

One example is a forecast issued at time index t0 for one trajectory:

  grid_in        (lookback, H/f, W/f, C)  coarse gridded field at t0 - lookback + 1 .. t0
                                     (f = grid_factor; block averages of the true field)
  sensor_coords  (n, 2)               sensor (x, y) positions in [0, 1]^2 (fixed per dataset)
  sensor_times   (k,)                 time indices of the readings (absolute)
  sensor_values  (k, n, C)            sensor readings, noisy if the noise level is > 0
  target         (horizon, H, W, C)   gridded field at t0 + 1 .. t0 + horizon
  traj_index     int                  trajectory index in the source file
  t0             int                  forecast time index

Protocol choices (docs/protocol.md, "Forecasting examples"):

* splits are by trajectory, fixed by a seeded shuffle and stored in splits/<system>.json
  together with the training-split noise scale;
* the grid input is coarse: each cell is the average of a grid_factor x grid_factor block of
  the true field (default 4, so 128 x 128 -> 32 x 32), while the target and the sensors use
  the true fine field; grid_factor = 1 (exact grid) is kept as a reference only;
* one sensor layout per dataset, from `SensorConfig.seed`;
* training uses every valid t0; validation and test use every `EVAL_T0_STRIDE`-th one;
* training draws fresh noise each epoch (call `set_epoch`); validation and test noise is
  fixed by the seed, so every model sees identical evaluation data.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import SYSTEMS, GroupedTrajectories, channel_std
from .sensors import SensorConfig, add_noise, available_times, bilinear_sample, place_sensors

LOOKBACK = 10
GRID_FACTOR = 4
HORIZON = 20
EVAL_T0_STRIDE = 10
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
SPLIT_SEED = 0
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- splits
def make_splits(n: int, fractions=SPLIT_FRACTIONS, seed: int = SPLIT_SEED) -> dict[str, np.ndarray]:
    """Shuffle trajectory indices 0..n-1 with `seed` and cut them into train/val/test.

    Each split is returned sorted. The test split gets whatever rounding leaves over.
    """
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must be three positive numbers summing to 1")
    perm = np.random.default_rng(seed).permutation(n)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    if n_train < 1 or n_val < 1 or n - n_train - n_val < 1:
        raise ValueError(f"n={n} is too small for fractions {fractions}")
    cuts = {"train": perm[:n_train], "val": perm[n_train:n_train + n_val], "test": perm[n_train + n_val:]}
    return {k: np.sort(v) for k, v in cuts.items()}


def write_split_file(path, system: str, n_trajectories: int, splits: dict[str, np.ndarray],
                     noise_scale, seed: int = SPLIT_SEED) -> None:
    spec = SYSTEMS[system]
    doc = {
        "system": system,
        "file": spec.file,
        "n_trajectories": int(n_trajectories),
        "seed": int(seed),
        "first_valid_t": spec.first_valid_t,
        "noise_scale": [float(s) for s in np.atleast_1d(noise_scale)],
        "noise_scale_note": "pooled per-channel std over the train split, time steps >= first_valid_t",
        **{k: [int(i) for i in splits[k]] for k in SPLITS},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # one line per key, so index lists stay compact and diffs stay readable
    lines = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in doc.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def read_split_file(path) -> dict:
    doc = json.loads(Path(path).read_text())
    for k in SPLITS:
        doc[k] = np.asarray(doc[k], dtype=int)
    doc["noise_scale"] = np.asarray(doc["noise_scale"], dtype=np.float64)
    return doc


def create_split_file(system: str, data_dir, out_path, seed: int = SPLIT_SEED) -> dict:
    """Make the splits for `system`, compute the train noise scale and write the split file."""
    spec = SYSTEMS[system]
    ds = GroupedTrajectories(Path(data_dir) / spec.file)
    try:
        splits = make_splits(len(ds), seed=seed)
        scale = channel_std(ds, splits["train"], first_t=spec.first_valid_t)
        write_split_file(out_path, system, len(ds), splits, scale, seed=seed)
    finally:
        ds.close()
    return read_split_file(out_path)


# --------------------------------------------------------------------------- coarse grid
def coarsen(field: np.ndarray, factor: int) -> np.ndarray:
    """Block-average (..., H, W, C) over factor x factor cells -> (..., H/factor, W/factor, C)."""
    if factor == 1:
        return field
    H, W = field.shape[-3], field.shape[-2]
    if factor < 1 or H % factor or W % factor:
        raise ValueError(f"grid {H}x{W} is not divisible by grid_factor={factor}")
    lead = field.shape[:-3]
    blocks = field.reshape(*lead, H // factor, factor, W // factor, factor, field.shape[-1])
    return blocks.mean(axis=(-4, -2), dtype=np.float64).astype(field.dtype)


def _linear_up_axis(a: np.ndarray, factor: int, axis: int) -> np.ndarray:
    n = a.shape[axis]
    # fine index x maps to coarse coordinate (x + 0.5) / factor - 0.5 (cell-centre alignment)
    src = (np.arange(n * factor) + 0.5) / factor - 0.5
    src = np.clip(src, 0, n - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (src - lo).astype(a.dtype)
    shape = [1] * a.ndim
    shape[axis] = -1
    w = w.reshape(shape)
    return np.take(a, lo, axis=axis) * (1 - w) + np.take(a, hi, axis=axis) * w


def upsample(field: np.ndarray, factor: int) -> np.ndarray:
    """Bilinear upsampling of a coarse (..., h, w, C) grid by `factor`, aligned on cell
    centres, the inverse layout of `coarsen`. Matches torch interpolate(mode="bilinear",
    align_corners=False)."""
    if factor == 1:
        return field
    return _linear_up_axis(_linear_up_axis(field, factor, field.ndim - 3), factor, field.ndim - 2)


# --------------------------------------------------------------------------- dataset
def valid_t0s(n_times: int, lookback: int, horizon: int, first_valid_t: int = 0, stride: int = 1) -> np.ndarray:
    """Forecast times whose lookback window starts at or after first_valid_t and whose
    horizon ends at or before the last time index. Starts at the earliest valid t0."""
    lo = first_valid_t + lookback - 1
    hi = n_times - 1 - horizon
    if hi < lo:
        raise ValueError(f"no valid t0: need {lookback} + {horizon} steps after t={first_valid_t}, "
                         f"have {n_times}")
    return np.arange(lo, hi + 1, stride)


class ForecastDataset:
    """Forecasting examples from one split of one system.

    trajectories   a reader (GroupedTrajectories, StackedVariables) or a list of (T, H, W, C)
                   arrays
    indices        trajectory indices that belong to this split
    sensor_cfg     sensors; `seed` fixes the layout, `noise_level` the noise
    scale          dataset-level per-channel noise scale (required when noise_level > 0)
    fresh_noise    True for training: noise changes with `set_epoch`. False for evaluation:
                   noise depends only on the example, so it is identical in every run
    noise_seed     base seed for the noise; defaults to sensor_cfg.seed
    grid_factor    coarsening of the grid input (1 = exact grid)
    """

    def __init__(self, trajectories, indices: Sequence[int], *, sensor_cfg: SensorConfig,
                 scale=None, lookback: int = LOOKBACK, horizon: int = HORIZON,
                 first_valid_t: int = 0, t0_stride: int = 1, fresh_noise: bool = False,
                 noise_seed: int | None = None, grid_factor: int = 1):
        if sensor_cfg.noise_level > 0 and scale is None:
            raise ValueError("noise_level > 0 needs a noise scale (the split file's noise_scale)")
        self.trajectories = trajectories
        self.indices = np.asarray(indices, dtype=int)
        if self.indices.size == 0:
            raise ValueError("indices is empty")
        self.cfg = sensor_cfg
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float32)
        self.lookback, self.horizon = lookback, horizon
        self.first_valid_t = first_valid_t
        self.fresh_noise = fresh_noise
        self.noise_seed = sensor_cfg.seed if noise_seed is None else noise_seed
        self.epoch = 0
        if grid_factor < 1:
            raise ValueError("grid_factor must be >= 1")
        self.grid_factor = int(grid_factor)

        n_times = getattr(trajectories, "n_times", None)
        if n_times is None:
            n_times = len(trajectories[int(self.indices[0])])
        self.n_times = int(n_times)
        self.t0s = valid_t0s(self.n_times, lookback, horizon, first_valid_t, t0_stride)
        # the same layout for every example
        self.coords = place_sensors(sensor_cfg.n_sensors, sensor_cfg.placement,
                                    np.random.default_rng(sensor_cfg.seed))
        # check the availability setting once
        available_times(int(self.t0s[0]), lookback, horizon, sensor_cfg.availability, first_valid_t)

    def __len__(self) -> int:
        return len(self.indices) * len(self.t0s)

    def set_epoch(self, epoch: int) -> None:
        """Change the training noise draw; has no effect when fresh_noise is False."""
        self.epoch = int(epoch)

    def example_id(self, k: int) -> tuple[int, int]:
        """(trajectory index in the file, t0) of example k."""
        if not 0 <= k < len(self):
            raise IndexError(k)
        return int(self.indices[k // len(self.t0s)]), int(self.t0s[k % len(self.t0s)])

    def _read(self, i: int, start: int, stop: int) -> np.ndarray:
        if hasattr(self.trajectories, "read"):
            arr = self.trajectories.read(i, slice(start, stop))
        else:
            arr = np.asarray(self.trajectories[i][start:stop], dtype=np.float32)
        return arr if arr.ndim == 4 else arr[..., None]

    def __getitem__(self, k: int) -> dict:
        if k < 0:
            k += len(self)
        i, t0 = self.example_id(k)
        start = t0 - self.lookback + 1
        stop = t0 + self.horizon + 1
        window = self._read(i, start, stop)  # times start .. t0 + horizon

        times = available_times(t0, self.lookback, self.horizon, self.cfg.availability, self.first_valid_t)
        clean = bilinear_sample(window[times - start], self.coords).astype(np.float32)
        if self.cfg.noise_level > 0:
            seed = [self.noise_seed, i, t0, self.epoch] if self.fresh_noise else [self.noise_seed, i, t0]
            values = add_noise(clean, self.cfg.noise_level, self.scale, np.random.default_rng(seed))
        else:
            values = clean

        return {
            "grid_in": coarsen(window[:self.lookback], self.grid_factor),
            "sensor_coords": self.coords.astype(np.float32),
            "sensor_times": times,
            "sensor_values": values,
            "target": window[self.lookback:],
            "traj_index": i,
            "t0": t0,
        }

    def describe(self) -> dict:
        """The settings that define this dataset, for logging next to results."""
        return {
            "n_examples": len(self), "n_trajectories": len(self.indices), "t0s": self.t0s.tolist(),
            "lookback": self.lookback, "horizon": self.horizon, "first_valid_t": self.first_valid_t,
            "grid_factor": self.grid_factor,
            "fresh_noise": self.fresh_noise, "noise_seed": self.noise_seed,
            "noise_scale": None if self.scale is None else self.scale.tolist(),
            "sensor_cfg": asdict(self.cfg),
        }


def load_split(system: str, split: str, sensor_cfg: SensorConfig, data_dir="data",
               split_dir="splits", lookback: int = LOOKBACK, horizon: int = HORIZON,
               eval_t0_stride: int = EVAL_T0_STRIDE, grid_factor: int = GRID_FACTOR) -> ForecastDataset:
    """The protocol dataset for one split of one system, read from data_dir and the split file."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    spec = SYSTEMS[system]
    doc = read_split_file(Path(split_dir) / f"{system}.json")
    if doc["first_valid_t"] != spec.first_valid_t:
        raise ValueError(f"split file first_valid_t={doc['first_valid_t']} disagrees with "
                         f"SYSTEMS[{system!r}]={spec.first_valid_t}; regenerate the split file")
    reader = GroupedTrajectories(Path(data_dir) / spec.file)
    if len(reader) != doc["n_trajectories"]:
        raise ValueError(f"{spec.file} has {len(reader)} trajectories, split file expects "
                         f"{doc['n_trajectories']}")
    train = split == "train"
    return ForecastDataset(reader, doc[split], sensor_cfg=sensor_cfg, scale=doc["noise_scale"],
                           lookback=lookback, horizon=horizon, first_valid_t=spec.first_valid_t,
                           t0_stride=1 if train else eval_t0_stride, fresh_noise=train,
                           grid_factor=grid_factor)
