# sparse-sensor-bench

An open benchmark and evaluation protocol for **learning physical operators from realistic
sparse sensor data**.

Weather, ocean, water and power systems are observed at a limited number of points, and those
observations are noisy and arrive only up to the time a forecast is made. Methods that combine
gridded simulations with scattered sensor readings are often evaluated without these
constraints. This project provides a common protocol, data pipeline and cost measurements so
that methods can be compared under conditions closer to deployment, measuring both accuracy
and computing cost.

**Status:** early development (Phase 1). Interfaces will change.

## Roadmap

| Phase | Period | Work |
|---|---|---|
| 1 | Dec 2026 – Feb 2027 | Data loaders, sensor-sampling protocol (noise, forecast-time availability, placement), cost-measurement harness |
| 2 | Mar – May 2027 | Baselines (FNO, U-Net, DeepONet/MIONet, multi-fidelity, GNOT, OFormer, cross-attention fusion), repeated runs, unseen resolutions |
| 3 | Jun – Jul 2027 | Real observational track: ERA5 reanalysis fields paired with NOAA ISD station observations |
| 4 | Aug – Sep 2027 | Public release of code, data-preparation scripts and results; preprint |

See [docs/protocol.md](docs/protocol.md) for the evaluation protocol.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Quick example

```python
import numpy as np
from ssbench import SensorConfig, observe

traj = np.random.default_rng(0).normal(size=(101, 128, 128, 1))  # (T, H, W, C)
cfg = SensorConfig(n_sensors=64, placement="clustered", noise_level=0.05,
                   availability="forecast_time", seed=0)
# scale: per-channel noise scale. On real data use the dataset-level value from
# ssbench.channel_std (see docs/protocol.md); here the synthetic field has std 1.
obs = observe(traj, t0=10, lookback=10, horizon=20, cfg=cfg, scale=1.0)
print(obs["coords"].shape, obs["values"].shape)  # (64, 2) (10, 64, 1)
```

## Data

The simulated systems come from [PDEBench](https://github.com/pdebench/PDEBench)
(Takamoto et al., NeurIPS 2022 Datasets and Benchmarks). Download the files with PDEBench's
own download scripts into `data/` (ignored by git), then check a file's layout with:

```bash
python scripts/inspect_h5.py data/2D_rdb_NA_NA.h5
```

## Forecasting examples

The train/val/test splits and the noise scales are fixed in `splits/<system>.json`
(created by `scripts/make_splits.py`, committed to git). With the data in `data/`:

```python
from ssbench import SensorConfig, load_split

cfg = SensorConfig(n_sensors=64, placement="clustered", noise_level=0.05, seed=0)
train = load_split("swe", "train", cfg)   # 57,600 examples, fresh noise each epoch
test = load_split("swe", "test", cfg)     # 800 examples, fixed noise
ex = test[0]
ex["grid_in"].shape        # (10, 128, 128, 1)  lookback window
ex["sensor_values"].shape  # (10, 64, 1)        readings up to t0
ex["target"].shape         # (20, 128, 128, 1)  forecast horizon
```

Score any predictor with `ssbench.metrics.evaluate`, which reports relative L2 (primary)
and scaled RMSE, overall and by lead time:

```python
import numpy as np
from ssbench import evaluate

def persistence(batch):  # repeat the last observed frame
    return np.repeat(batch["grid_in"][:, -1:], batch["target"].shape[1], axis=1)

evaluate(persistence, test)["rel_l2"]  # 0.061 on swe
```

For PyTorch, wrap a split in `ssbench.torch_dataset.TorchForecastDataset` (needs
`pip install -e ".[torch]"`) and call `set_epoch(epoch)` at the start of each epoch.

## License

MIT
