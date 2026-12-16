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

## License

MIT
