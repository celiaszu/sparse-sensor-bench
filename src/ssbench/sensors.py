"""Sparse sensor sampling for 2D spatio-temporal fields.

Conventions
-----------
* A trajectory is an array of shape (T, H, W, C): time, rows (y), columns (x), channels.
  2D inputs of shape (T, H, W) are treated as C = 1.
* The domain is the unit square [0, 1]^2. Grid row i sits at y = i / (H - 1) and
  grid column j sits at x = j / (W - 1).
* Sensor positions are continuous (x, y) coordinates, so sensors need not sit on grid
  points. Readings at off-grid positions are obtained by bilinear interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PLACEMENTS = ("uniform", "clustered", "jittered_grid")
AVAILABILITY = ("forecast_time", "oracle")


# --------------------------------------------------------------------------- placement
def place_sensors(n: int, strategy: str = "uniform", rng: np.random.Generator | None = None,
                  n_clusters: int = 4, spread: float = 0.08, jitter: float = 1.0) -> np.ndarray:
    """Return an (n, 2) array of sensor (x, y) coordinates in [0, 1]^2.

    strategy:
      uniform        independent uniform positions
      clustered      Gaussian clusters around `n_clusters` random centres (std `spread`);
                     mimics stations concentrated in a few regions
      jittered_grid  a sparse regular grid with each sensor moved randomly within its cell
                     (`jitter` = 0 gives the exact cell centres)
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = rng if rng is not None else np.random.default_rng()

    if strategy == "uniform":
        return rng.uniform(0.0, 1.0, size=(n, 2))

    if strategy == "clustered":
        centres = rng.uniform(0.1, 0.9, size=(n_clusters, 2))
        which = rng.integers(0, n_clusters, size=n)
        pts = centres[which] + rng.normal(0.0, spread, size=(n, 2))
        pts = np.abs(pts)            # reflect at 0
        pts = 1.0 - np.abs(1.0 - pts)  # reflect at 1
        return np.clip(pts, 0.0, 1.0)

    if strategy == "jittered_grid":
        k = int(np.ceil(np.sqrt(n)))
        cell = 1.0 / k
        ii, jj = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        centres = np.stack([(jj.ravel() + 0.5) * cell, (ii.ravel() + 0.5) * cell], axis=1)
        chosen = centres[rng.choice(k * k, size=n, replace=False)]
        offsets = rng.uniform(-0.5, 0.5, size=(n, 2)) * cell * jitter
        return np.clip(chosen + offsets, 0.0, 1.0)

    raise ValueError(f"unknown placement {strategy!r}; choose from {PLACEMENTS}")


# --------------------------------------------------------------------------- reading values
def bilinear_sample(field: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Interpolate `field` of shape (..., H, W, C) at (n, 2) coords. Returns (..., n, C)."""
    H, W = field.shape[-3], field.shape[-2]
    if H < 2 or W < 2:
        raise ValueError("field must be at least 2x2")
    x = coords[:, 0] * (W - 1)
    y = coords[:, 1] * (H - 1)
    j0 = np.clip(np.floor(x).astype(int), 0, W - 2)
    i0 = np.clip(np.floor(y).astype(int), 0, H - 2)
    dx = (x - j0)[:, None]
    dy = (y - i0)[:, None]
    f00 = field[..., i0, j0, :]
    f01 = field[..., i0, j0 + 1, :]
    f10 = field[..., i0 + 1, j0, :]
    f11 = field[..., i0 + 1, j0 + 1, :]
    return ((1 - dx) * (1 - dy) * f00 + dx * (1 - dy) * f01
            + (1 - dx) * dy * f10 + dx * dy * f11)


def add_noise(values: np.ndarray, level: float, scale, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add Gaussian noise with standard deviation `level * scale`.

    `scale` is a scalar or a per-channel array (broadcast over the last axis), normally the
    standard deviation of the field, so `level` = 0.05 means noise at 5% of the signal spread.
    """
    if level < 0:
        raise ValueError("noise level must be non-negative")
    if level == 0:
        return values.copy()
    rng = rng if rng is not None else np.random.default_rng()
    sigma = level * np.asarray(scale, dtype=values.dtype)
    return values + rng.normal(0.0, 1.0, size=values.shape).astype(values.dtype) * sigma


# --------------------------------------------------------------------------- time availability
def available_times(t0: int, lookback: int, horizon: int, availability: str,
                    first_valid_t: int = 0) -> np.ndarray:
    """Time indices at which sensor readings may be used for a forecast issued at t0.

    forecast_time  only readings up to and including t0 (what exists when the forecast is made)
    oracle         also readings inside the prediction window t0+1 .. t0+horizon; this matches
                   evaluation settings that draw sensor data from the prediction interval and is
                   kept only as a reference point

    `first_valid_t` is the earliest time index a window may include. Systems whose first
    frame is not a physical state (e.g. random-noise initial conditions) set it to 1.
    """
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and horizon must be at least 1")
    if first_valid_t < 0:
        raise ValueError("first_valid_t must be >= 0")
    start = t0 - lookback + 1
    if start < first_valid_t:
        raise ValueError(f"window starts at t={start}, before first_valid_t={first_valid_t}; "
                         f"use t0 >= {first_valid_t + lookback - 1}")
    if availability == "forecast_time":
        return np.arange(start, t0 + 1)
    if availability == "oracle":
        return np.arange(start, t0 + horizon + 1)
    raise ValueError(f"unknown availability {availability!r}; choose from {AVAILABILITY}")


# --------------------------------------------------------------------------- one call
@dataclass
class SensorConfig:
    n_sensors: int = 64
    placement: str = "uniform"
    noise_level: float = 0.0
    availability: str = "forecast_time"
    seed: int = 0


def observe(traj: np.ndarray, t0: int, lookback: int, horizon: int, cfg: SensorConfig,
            scale=None, first_valid_t: int = 0) -> dict:
    """Simulate sparse sensor readings from one trajectory.

    Returns a dict with
      coords  (n, 2)        sensor (x, y) positions
      times   (k,)          time indices of the readings
      values  (k, n, C)     readings (noisy if cfg.noise_level > 0)
      target_times (horizon,) time indices the forecast must predict

    `scale` is the noise scale: a scalar or per-channel array, so the noise standard deviation
    is `cfg.noise_level * scale`. Under the protocol it is the dataset-level per-channel std
    from `ssbench.data.channel_std`, the same for every trajectory. It is required when
    `cfg.noise_level > 0`. `first_valid_t` is passed to `available_times`.
    """
    if traj.ndim == 3:
        traj = traj[..., None]
    if traj.ndim != 4:
        raise ValueError("traj must have shape (T, H, W) or (T, H, W, C)")
    T = traj.shape[0]
    if t0 + horizon >= T:
        raise ValueError(f"t0 + horizon = {t0 + horizon} is beyond the last time index {T - 1}")

    if cfg.noise_level > 0 and scale is None:
        raise ValueError("noise_level > 0 needs a noise scale; pass scale= "
                         "(dataset-level per-channel std from ssbench.data.channel_std)")

    rng = np.random.default_rng(cfg.seed)
    coords = place_sensors(cfg.n_sensors, cfg.placement, rng)
    times = available_times(t0, lookback, horizon, cfg.availability, first_valid_t)
    clean = bilinear_sample(traj[times], coords)
    values = add_noise(clean, cfg.noise_level, 1.0 if scale is None else scale, rng)
    return {
        "coords": coords,
        "times": times,
        "values": values,
        "target_times": np.arange(t0 + 1, t0 + horizon + 1),
    }
