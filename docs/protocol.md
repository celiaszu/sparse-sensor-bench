# Evaluation protocol (draft v0.2)

This document defines how sensor observations are simulated and how models are compared.
It will change during Phase 1; changes are recorded in the git history.

## Motivation

Neural operators that fuse gridded fields with scattered sensor readings are usually
evaluated under conditions that are easier than real deployment:

1. sensor readings are exact (no measurement noise);
2. sensor readings may come from inside the prediction interval, which a real forecast
   could not use;
3. results are reported for a single training run and a single sensor layout;
4. comparisons omit strong operator baselines (DeepONet-family, multi-fidelity and
   attention-based operators);
5. models are tested only at the training resolution;
6. data come from simulations rather than real observation networks.

This benchmark makes each of these conditions an explicit, controlled setting.

## Forecasting task

A forecast is issued at time index `t0`. The model receives

- the gridded field over a lookback window `t0 - lookback + 1 .. t0`, and
- sparse sensor readings (positions, times, values),

and predicts the gridded field at `t0 + 1 .. t0 + horizon`.

## Sensor settings

| Setting | Values (v0.1) | Code |
|---|---|---|
| Number of sensors | 16, 64, 256 | `SensorConfig.n_sensors` |
| Placement | uniform, clustered, jittered grid | `place_sensors` |
| Measurement noise | 0, 0.01, 0.05, 0.10 × dataset-level channel std | `add_noise`, `channel_std` |
| Time availability | **forecast_time** (default); oracle (reference only) | `available_times` |

- **Positions** are continuous coordinates in [0, 1]² relative to the grid: (0, 0) is the
  first grid point and (1, 1) the last, whatever the system's physical domain. Readings at
  off-grid positions use bilinear interpolation of the simulated field.
- **Noise** is Gaussian with standard deviation `level × std`, where `std` is the
  **dataset-level** per-channel standard deviation, pooled over the training trajectories
  and over time steps `t ≥ first_valid_t` (`ssbench.data.channel_std`). It is computed once
  and used for every trajectory and split, so a noise level means the same absolute
  measurement error everywhere, as for a physical instrument. Because the field's own spread
  changes over time, the noise-to-signal ratio at a given time step can be above or below
  `level`.
- **forecast_time** uses only readings at times ≤ `t0`. **oracle** also uses readings in the
  prediction window and is reported only to show how much that assumption inflates results.
- **First valid time.** Forecast windows (lookback and, under oracle, sensor readings) must
  start at or after the system's `first_valid_t`, i.e. `t0 ≥ first_valid_t + lookback − 1`.
- Every setting is generated from a fixed seed, so all models see identical sensor data.

### Why the noise scale is dataset-level and skips the initial frame (v0.2)

v0.1 scaled noise by the standard deviation of each trajectory, including `t = 0`. In 2D
diffusion–reaction the stored `t = 0` frame is unit-variance white noise (std ≈ 1.0 per
channel) that diffusion smooths to std ≈ 0.12 / 0.05 by `t = 1`. Including it inflated the
scale to 0.14 / 0.11, so a nominal 5% noise level was about 13% / 40% of the field's spread
at `t = 10` for the two channels. Over the first 100 trajectories the v0.2 scale is
0.104 / 0.051 (≈ 9% / 19% at `t = 10`, where this field's spread is near its minimum).
Shallow water was barely affected (scale 0.113; its spread stays between 0.09 and 0.18).

## Systems (from PDEBench)

| System | Key | File | Layout | Shape per trajectory | Channels | `first_valid_t` | Physical domain, time |
|---|---|---|---|---|---|---|---|
| 2D shallow-water | `swe` | `2D_rdb_NA_NA.h5` | grouped | 1000 × (101, 128, 128, 1) | h | 0 | [−2.5, 2.5]², t ∈ [0, 1] |
| 2D diffusion–reaction | `diff_react` | `2D_diff-react_NA_NA.h5` | grouped | 1000 × (101, 128, 128, 2) | u, v | 1 | [−1, 1]², t ∈ [0, 5] |
| 2D Navier–Stokes | — | to be selected in Phase 1 | — | — | — | — | — |

These facts are recorded in `ssbench.data.SYSTEMS`.

## Reporting

- Error: relative L2 on the predicted fields, per system and per sensor setting.
- Variation: mean and standard deviation over at least 3 training seeds × 3 sensor layouts.
- Cost: parameter count, median and 90th-percentile inference latency, peak GPU memory,
  with the hardware stated.
- Resolution: evaluation at the training resolution and at least one unseen resolution.
