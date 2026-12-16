import numpy as np
import pytest

from ssbench.forecast import ForecastDataset
from ssbench.metrics import (ErrorAccumulator, evaluate, format_mean_std, relative_l2,
                             scaled_rmse, summarize_runs)
from ssbench.sensors import SensorConfig


def rand(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


# ------------------------------------------------------------------ relative L2
def test_relative_l2_known_values():
    target = np.ones((3, 4, 5, 2))
    assert relative_l2(target, target) == 0.0
    assert relative_l2(np.zeros_like(target), target) == pytest.approx(1.0)
    assert relative_l2(1.1 * target, target) == pytest.approx(0.1)


def test_relative_l2_hand_computed_per_channel_then_mean():
    t = rand(2, 6, 7, 2)
    p = t + rand(2, 6, 7, 2, seed=1) * np.array([0.1, 0.5])
    want = np.mean([np.linalg.norm(p[..., c] - t[..., c]) / np.linalg.norm(t[..., c]) for c in range(2)])
    assert relative_l2(p, t) == pytest.approx(want)


def test_relative_l2_shapes_batch_and_per_lead():
    t, p = rand(8, 5, 6, 7, 3), rand(8, 5, 6, 7, 3, seed=1)
    assert relative_l2(p, t).shape == (8,)
    assert relative_l2(p, t, per_lead=True).shape == (8, 5)
    # each batch entry is computed on its own
    np.testing.assert_allclose(relative_l2(p, t)[3], relative_l2(p[3], t[3]))
    np.testing.assert_allclose(relative_l2(p, t, per_lead=True)[3, 2],
                               relative_l2(p[3, 2:3], t[3, 2:3]))


def test_relative_l2_rejects_bad_input():
    with pytest.raises(ValueError, match="shape"):
        relative_l2(np.ones((2, 3, 4, 1)), np.ones((2, 3, 4, 2)))
    with pytest.raises(ValueError):
        relative_l2(np.ones((3, 4, 1)), np.ones((3, 4, 1)))
    with pytest.raises(ValueError, match="undefined"):
        relative_l2(np.ones((2, 3, 4, 1)), np.zeros((2, 3, 4, 1)))


# ------------------------------------------------------------------ scaled RMSE
def test_scaled_rmse_ignores_the_mean_but_relative_l2_does_not():
    rng = np.random.default_rng(0)
    anomaly = rng.normal(size=(4, 5, 6, 1)) * 0.1
    err = rng.normal(size=(4, 5, 6, 1)) * 0.01
    low, high = anomaly, anomaly + 1.0  # same variation, different mean
    s_low = scaled_rmse(low + err, low, scale=0.1)
    s_high = scaled_rmse(high + err, high, scale=0.1)
    assert s_low == pytest.approx(s_high)
    assert s_low == pytest.approx(np.sqrt(np.mean(err**2)) / 0.1)
    assert relative_l2(high + err, high) < relative_l2(low + err, low) / 5


def test_scaled_rmse_per_channel_scale():
    t = np.zeros((2, 3, 3, 2))
    p = t + np.array([0.2, 0.2])
    assert scaled_rmse(p, t, scale=[0.1, 0.4]) == pytest.approx((2.0 + 0.5) / 2)
    with pytest.raises(ValueError):
        scaled_rmse(p, t, scale=[0.1, 0.0])


# ------------------------------------------------------------------ accumulation
def test_accumulator_matches_one_shot():
    t, p = rand(10, 4, 5, 5, 2), rand(10, 4, 5, 5, 2, seed=1)
    acc = ErrorAccumulator(scale=[1.0, 2.0])
    acc.add(p[:3], t[:3])
    acc.add(p[3], t[3])  # a single example
    acc.add(p[4:], t[4:])
    r = acc.result()
    assert r["n_examples"] == 10
    assert r["rel_l2"] == pytest.approx(relative_l2(p, t).mean())
    np.testing.assert_allclose(r["rel_l2_by_lead"], relative_l2(p, t, per_lead=True).mean(axis=0))
    assert r["scaled_rmse"] == pytest.approx(scaled_rmse(p, t, [1.0, 2.0]).mean())
    assert len(r["scaled_rmse_by_lead"]) == 4


def test_evaluate_on_forecast_dataset():
    trajs = list(np.random.default_rng(0).normal(size=(3, 30, 6, 6, 1)) + 2.0)
    ds = ForecastDataset(trajs, [0, 2], sensor_cfg=SensorConfig(n_sensors=4), scale=[1.0],
                         lookback=4, horizon=5, t0_stride=3)

    def perfect(batch):
        return batch["target"]

    def persistence(batch):
        return np.repeat(batch["grid_in"][:, -1:], batch["target"].shape[1], axis=1)

    assert evaluate(perfect, ds, batch_size=4)["rel_l2"] == 0.0
    r = evaluate(persistence, ds, batch_size=4)
    assert r["n_examples"] == len(ds)
    want = np.mean([relative_l2(np.repeat(ds[k]["grid_in"][-1:], 5, axis=0), ds[k]["target"])
                    for k in range(len(ds))])
    assert r["rel_l2"] == pytest.approx(want)


# ------------------------------------------------------------------ across runs
def grid_runs(values):
    return [{"train_seed": s, "layout_seed": l, "rel_l2": values[s][l]}
            for s in range(len(values)) for l in range(len(values[0]))]


def test_summarize_runs_mean_std_and_breakdown():
    vals = [[0.10, 0.20, 0.30], [0.11, 0.21, 0.31], [0.12, 0.22, 0.32]]
    s = summarize_runs(grid_runs(vals))
    flat = np.array(vals).ravel()
    assert s["mean"] == pytest.approx(flat.mean())
    assert s["std"] == pytest.approx(flat.std(ddof=1))
    assert s["n_runs"] == 9 and s["meets_protocol"]
    # layout drives the variation here, training seed barely does
    assert s["std_across_layouts"] == pytest.approx(0.1)
    assert s["std_across_seeds"] == pytest.approx(0.01)
    assert format_mean_std(s, digits=3) == f"{flat.mean():.3f} ± {flat.std(ddof=1):.3f} (n=9)"


def test_summarize_runs_checks_grid():
    runs = grid_runs([[0.1, 0.2], [0.1, 0.2]])
    assert not summarize_runs(runs)["meets_protocol"]
    with pytest.raises(ValueError, match="duplicate"):
        summarize_runs(runs + [runs[0]])
    with pytest.raises(ValueError, match="missing"):
        summarize_runs(runs[:-1])
    with pytest.raises(ValueError):
        summarize_runs([])
