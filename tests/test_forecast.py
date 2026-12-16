import pickle

import h5py
import numpy as np
import pytest

from ssbench.data import GroupedTrajectories
from ssbench.forecast import (ForecastDataset, make_splits, read_split_file, valid_t0s,
                              write_split_file)
from ssbench.sensors import SensorConfig, bilinear_sample, place_sensors


def make_trajs(n=6, T=40, H=9, W=11, C=2, seed=0):
    return np.random.default_rng(seed).normal(size=(n, T, H, W, C)).astype(np.float32)


@pytest.fixture
def h5_trajs(tmp_path):
    trajs = make_trajs()
    path = tmp_path / "grouped.h5"
    with h5py.File(path, "w") as f:
        for i, tr in enumerate(trajs):
            f.create_group(f"{i:04d}").create_dataset("data", data=tr)
    return str(path), trajs


# ------------------------------------------------------------------ splits
def test_splits_disjoint_complete_and_deterministic():
    a = make_splits(1000, seed=0)
    b = make_splits(1000, seed=0)
    assert [len(a[k]) for k in ("train", "val", "test")] == [800, 100, 100]
    allidx = np.concatenate([a["train"], a["val"], a["test"]])
    np.testing.assert_array_equal(np.sort(allidx), np.arange(1000))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.array_equal(a["test"], make_splits(1000, seed=1)["test"])


def test_splits_reject_bad_input():
    with pytest.raises(ValueError):
        make_splits(10, fractions=(0.5, 0.5, 0.0))
    with pytest.raises(ValueError):
        make_splits(3, fractions=(0.8, 0.1, 0.1))


def test_split_file_round_trip(tmp_path):
    splits = make_splits(50)
    path = tmp_path / "splits" / "diff_react.json"
    write_split_file(path, "diff_react", 50, splits, [0.1, 0.05])
    doc = read_split_file(path)
    assert doc["first_valid_t"] == 1 and doc["n_trajectories"] == 50
    np.testing.assert_allclose(doc["noise_scale"], [0.1, 0.05])
    for k in splits:
        np.testing.assert_array_equal(doc[k], splits[k])


# ------------------------------------------------------------------ t0 grid
def test_valid_t0s():
    np.testing.assert_array_equal(valid_t0s(101, 10, 20, 0), np.arange(9, 81))
    np.testing.assert_array_equal(valid_t0s(101, 10, 20, 1, stride=10), np.arange(10, 81, 10))
    np.testing.assert_array_equal(valid_t0s(101, 10, 20, 0, stride=10), np.arange(9, 80, 10))
    with pytest.raises(ValueError):
        valid_t0s(20, 10, 20)


# ------------------------------------------------------------------ examples
def test_example_contents_match_trajectory():
    trajs = make_trajs()
    cfg = SensorConfig(n_sensors=12, placement="clustered", seed=3)
    ds = ForecastDataset(list(trajs), [1, 4], sensor_cfg=cfg, lookback=5, horizon=7, first_valid_t=1)
    assert len(ds) == 2 * len(ds.t0s)
    assert ds.t0s[0] == 5  # window 1..5
    for k in [0, len(ds) // 2, len(ds) - 1]:
        ex = ds[k]
        i, t0 = ex["traj_index"], ex["t0"]
        tr = trajs[i]
        np.testing.assert_array_equal(ex["grid_in"], tr[t0 - 4:t0 + 1])
        np.testing.assert_array_equal(ex["target"], tr[t0 + 1:t0 + 8])
        np.testing.assert_array_equal(ex["sensor_times"], np.arange(t0 - 4, t0 + 1))
        assert ex["sensor_times"].min() >= 1
        expected = bilinear_sample(tr[ex["sensor_times"]], place_sensors(12, "clustered", np.random.default_rng(3)))
        np.testing.assert_allclose(ex["sensor_values"], expected, rtol=1e-5, atol=1e-6)
        assert ex["sensor_values"].shape == (5, 12, 2)


def test_forecast_time_never_reads_the_future_but_oracle_does():
    trajs = make_trajs()
    ft = ForecastDataset(list(trajs), [0], sensor_cfg=SensorConfig(availability="forecast_time"),
                         lookback=5, horizon=7)
    orc = ForecastDataset(list(trajs), [0], sensor_cfg=SensorConfig(availability="oracle"),
                          lookback=5, horizon=7)
    for k in range(len(ft)):
        assert ft[k]["sensor_times"].max() == ft[k]["t0"]
        assert orc[k]["sensor_times"].max() == orc[k]["t0"] + 7


def test_layout_fixed_across_examples_and_set_by_seed():
    trajs = list(make_trajs())
    a = ForecastDataset(trajs, [0, 1], sensor_cfg=SensorConfig(seed=0), lookback=5, horizon=7)
    b = ForecastDataset(trajs, [2], sensor_cfg=SensorConfig(seed=0), lookback=5, horizon=7)
    c = ForecastDataset(trajs, [0, 1], sensor_cfg=SensorConfig(seed=1), lookback=5, horizon=7)
    np.testing.assert_array_equal(a[0]["sensor_coords"], a[len(a) - 1]["sensor_coords"])
    np.testing.assert_array_equal(a[0]["sensor_coords"], b[0]["sensor_coords"])
    assert not np.array_equal(a[0]["sensor_coords"], c[0]["sensor_coords"])


def test_eval_noise_is_fixed_and_train_noise_changes_by_epoch():
    trajs = list(make_trajs())
    cfg = SensorConfig(noise_level=0.1, seed=0)
    ev = ForecastDataset(trajs, [0, 1], sensor_cfg=cfg, scale=[1.0, 2.0], lookback=5, horizon=7)
    ev.set_epoch(5)  # ignored for evaluation
    np.testing.assert_array_equal(ev[3]["sensor_values"], ev[3]["sensor_values"])
    ev2 = ForecastDataset(trajs, [0, 1], sensor_cfg=cfg, scale=[1.0, 2.0], lookback=5, horizon=7)
    np.testing.assert_array_equal(ev[3]["sensor_values"], ev2[3]["sensor_values"])

    tr = ForecastDataset(trajs, [0, 1], sensor_cfg=cfg, scale=[1.0, 2.0], lookback=5, horizon=7,
                         fresh_noise=True)
    e0 = tr[3]["sensor_values"]
    np.testing.assert_array_equal(e0, tr[3]["sensor_values"])  # reproducible within an epoch
    tr.set_epoch(1)
    assert not np.array_equal(e0, tr[3]["sensor_values"])
    # different examples get different noise
    clean = ForecastDataset(trajs, [0, 1], sensor_cfg=SensorConfig(seed=0), lookback=5, horizon=7)
    n3 = ev[3]["sensor_values"] - clean[3]["sensor_values"]
    n4 = ev[4]["sensor_values"] - clean[4]["sensor_values"]
    assert not np.allclose(n3, n4)


def test_noise_requires_scale():
    with pytest.raises(ValueError, match="scale"):
        ForecastDataset(list(make_trajs()), [0], sensor_cfg=SensorConfig(noise_level=0.05))


def test_h5_reader_gives_same_examples_and_pickles(h5_trajs):
    path, trajs = h5_trajs
    reader = GroupedTrajectories(path)
    assert reader.n_times == trajs.shape[1]
    np.testing.assert_array_equal(reader.read(2, slice(3, 8)), trajs[2, 3:8])
    cfg = SensorConfig(n_sensors=8, noise_level=0.05, seed=2)
    a = ForecastDataset(reader, [2, 5], sensor_cfg=cfg, scale=[1.0, 1.0], lookback=5, horizon=7)
    b = ForecastDataset(list(trajs), [2, 5], sensor_cfg=cfg, scale=[1.0, 1.0], lookback=5, horizon=7)
    for k in [0, 7, len(a) - 1]:
        for key in ("grid_in", "target", "sensor_values"):
            np.testing.assert_array_equal(a[k][key], b[k][key])
    # DataLoader workers receive a pickled copy; the file handle must reopen there
    c = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(c[0]["grid_in"], a[0]["grid_in"])
    reader.close()


def test_torch_wrapper():
    torch = pytest.importorskip("torch")
    from ssbench.torch_dataset import TorchForecastDataset

    base = ForecastDataset(list(make_trajs()), [0, 1], sensor_cfg=SensorConfig(n_sensors=8),
                           lookback=5, horizon=7)
    ds = TorchForecastDataset(base)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
    assert batch["grid_in"].shape == (4, 5, 9, 11, 2)
    assert batch["sensor_values"].shape == (4, 5, 8, 2)
    assert batch["t0"].shape == (4,)


# ------------------------------------------------------------------ coarse grid
from ssbench.forecast import coarsen, upsample  # noqa: E402


def test_coarsen_is_block_average():
    f = np.arange(2 * 8 * 12 * 2, dtype=np.float32).reshape(2, 8, 12, 2)
    c = coarsen(f, 4)
    assert c.shape == (2, 2, 3, 2)
    np.testing.assert_allclose(c[1, 1, 2, 0], f[1, 4:8, 8:12, 0].mean())
    assert coarsen(f, 1) is f
    with pytest.raises(ValueError, match="divisible"):
        coarsen(f, 5)


def test_upsample_of_coarsened_linear_field_is_exact_away_from_edges():
    H = W = 32
    y = np.arange(H)[:, None, None]
    x = np.arange(W)[None, :, None]
    f = (0.3 * x + 0.7 * y + 1.0).astype(np.float64)
    up = upsample(coarsen(f, 4), 4)
    assert up.shape == f.shape
    np.testing.assert_allclose(up[2:-2, 2:-2], f[2:-2, 2:-2], atol=1e-12)


def test_dataset_coarse_grid_input_full_resolution_target():
    trajs = make_trajs(H=12, W=8)
    ds = ForecastDataset(list(trajs), [0, 3], sensor_cfg=SensorConfig(n_sensors=5), lookback=5, horizon=7,
                         grid_factor=4)
    ex = ds[2]
    i, t0 = ex["traj_index"], ex["t0"]
    assert ex["grid_in"].shape == (5, 3, 2, 2)
    assert ex["target"].shape == (7, 12, 8, 2)
    np.testing.assert_allclose(ex["grid_in"], coarsen(trajs[i][t0 - 4:t0 + 1], 4), rtol=1e-6)
    # sensors still read the fine field
    exact = ForecastDataset(list(trajs), [0, 3], sensor_cfg=SensorConfig(n_sensors=5), lookback=5, horizon=7)
    np.testing.assert_array_equal(ex["sensor_values"], exact[2]["sensor_values"])
    assert ds.describe()["grid_factor"] == 4
