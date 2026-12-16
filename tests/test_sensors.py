import numpy as np
import pytest

from ssbench.sensors import (SensorConfig, add_noise, available_times, bilinear_sample,
                             observe, place_sensors)


def linear_field(T=3, H=17, W=33, C=2):
    """f(x, y) = a*x + b*y + c, which bilinear interpolation reproduces exactly."""
    t = np.arange(T)[:, None, None, None]
    y = np.linspace(0, 1, H)[None, :, None, None]
    x = np.linspace(0, 1, W)[None, None, :, None]
    c = np.arange(C)[None, None, None, :]
    return 2.0 * x + 3.0 * y + t + c


@pytest.mark.parametrize("strategy", ["uniform", "clustered", "jittered_grid"])
def test_placement_shape_range_and_seed(strategy):
    a = place_sensors(50, strategy, np.random.default_rng(1))
    b = place_sensors(50, strategy, np.random.default_rng(1))
    assert a.shape == (50, 2)
    assert a.min() >= 0 and a.max() <= 1
    np.testing.assert_array_equal(a, b)


def test_unknown_placement():
    with pytest.raises(ValueError):
        place_sensors(5, "nope")


def test_bilinear_exact_on_grid_points():
    rng = np.random.default_rng(0)
    field = rng.normal(size=(2, 9, 12, 1))
    i, j = 4, 7
    coords = np.array([[j / 11, i / 8]])
    np.testing.assert_allclose(bilinear_sample(field, coords)[:, 0, 0], field[:, i, j, 0])


def test_bilinear_exact_on_linear_field():
    field = linear_field()
    coords = np.random.default_rng(2).uniform(size=(40, 2))
    got = bilinear_sample(field, coords)
    x, y = coords[:, 0], coords[:, 1]
    for t in range(field.shape[0]):
        for c in range(field.shape[3]):
            np.testing.assert_allclose(got[t, :, c], 2 * x + 3 * y + t + c, atol=1e-12)


def test_forecast_time_never_uses_future_readings():
    times = available_times(t0=10, lookback=4, horizon=5, availability="forecast_time")
    np.testing.assert_array_equal(times, [7, 8, 9, 10])
    oracle = available_times(t0=10, lookback=4, horizon=5, availability="oracle")
    assert oracle.max() == 15


def test_noise_zero_is_identity_and_level_scales():
    v = np.zeros((200, 500, 1))
    np.testing.assert_array_equal(add_noise(v, 0.0, 1.0), v)
    noisy = add_noise(v, 0.1, 2.0, np.random.default_rng(3))
    assert abs(noisy.std() - 0.2) < 0.01


def test_observe_shapes():
    traj = np.random.default_rng(4).normal(size=(20, 16, 16))
    out = observe(traj, t0=9, lookback=5, horizon=10, cfg=SensorConfig(n_sensors=30, noise_level=0.05),
                  scale=1.0)
    assert out["values"].shape == (5, 30, 1)
    assert out["times"].max() == 9
    np.testing.assert_array_equal(out["target_times"], np.arange(10, 20))


def test_observe_rejects_horizon_past_end():
    traj = np.zeros((10, 8, 8))
    with pytest.raises(ValueError):
        observe(traj, t0=5, lookback=2, horizon=5, cfg=SensorConfig())


def test_window_respects_first_valid_t():
    # window 0..4 is fine by default but starts before t=1 when first_valid_t=1
    np.testing.assert_array_equal(available_times(4, 5, 3, "forecast_time"), np.arange(0, 5))
    with pytest.raises(ValueError, match="first_valid_t"):
        available_times(4, 5, 3, "forecast_time", first_valid_t=1)
    with pytest.raises(ValueError, match="first_valid_t"):
        available_times(4, 5, 3, "oracle", first_valid_t=1)
    np.testing.assert_array_equal(available_times(5, 5, 3, "forecast_time", first_valid_t=1),
                                  np.arange(1, 6))
    traj = np.zeros((20, 8, 8))
    with pytest.raises(ValueError, match="first_valid_t"):
        observe(traj, t0=4, lookback=5, horizon=3, cfg=SensorConfig(), first_valid_t=1)


def test_observe_requires_scale_when_noisy():
    traj = np.zeros((20, 8, 8, 2))
    with pytest.raises(ValueError, match="scale"):
        observe(traj, t0=9, lookback=5, horizon=5, cfg=SensorConfig(noise_level=0.05))
    # noise-free readings need no scale
    out = observe(traj, t0=9, lookback=5, horizon=5, cfg=SensorConfig(noise_level=0.0))
    np.testing.assert_array_equal(out["values"], 0.0)


def test_noise_uses_given_scale_not_trajectory_spread():
    # Two trajectories with very different spread get identical noise for the same scale and
    # seed: the noise depends on the dataset-level scale only.
    cfg = SensorConfig(n_sensors=400, noise_level=0.1, seed=7)
    quiet = np.zeros((30, 16, 16, 2))
    loud = quiet.copy()
    loud[0] = np.random.default_rng(0).normal(scale=100.0, size=loud[0].shape)  # only in an unused frame
    scale = np.array([1.0, 3.0])
    a = observe(quiet, t0=20, lookback=10, horizon=5, cfg=cfg, scale=scale)
    b = observe(loud, t0=20, lookback=10, horizon=5, cfg=cfg, scale=scale)
    np.testing.assert_array_equal(a["values"], b["values"])
    np.testing.assert_allclose(a["values"].std(axis=(0, 1)), 0.1 * scale, rtol=0.05)
