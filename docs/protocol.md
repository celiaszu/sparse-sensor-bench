# Evaluation protocol (draft v0.1)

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
| Measurement noise | 0, 0.01, 0.05, 0.10 × field std | `add_noise` |
| Time availability | **forecast_time** (default); oracle (reference only) | `available_times` |

- **Positions** are continuous coordinates in [0, 1]²; readings at off-grid positions use
  bilinear interpolation of the simulated field.
- **Noise** is Gaussian with standard deviation `level × std`, where `std` is the
  per-channel standard deviation of the trajectory (v0.1; a dataset-level scale may replace it).
- **forecast_time** uses only readings at times ≤ `t0`. **oracle** also uses readings in the
  prediction window and is reported only to show how much that assumption inflates results.
- Every setting is generated from a fixed seed, so all models see identical sensor data.

## Systems (from PDEBench)

| System | File | Layout |
|---|---|---|
| 2D shallow-water | `2D_rdb_NA_NA.h5` | grouped |
| 2D diffusion–reaction | `2D_diff-react_NA_NA.h5` | grouped |
| 2D Navier–Stokes | to be selected in Phase 1 | — |

## Reporting

- Error: relative L2 on the predicted fields, per system and per sensor setting.
- Variation: mean and standard deviation over at least 3 training seeds × 3 sensor layouts.
- Cost: parameter count, median and 90th-percentile inference latency, peak GPU memory,
  with the hardware stated.
- Resolution: evaluation at the training resolution and at least one unseen resolution.
