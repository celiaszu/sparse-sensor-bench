import h5py
import numpy as np
import pytest

from ssbench.data import SYSTEMS, GroupedTrajectories, channel_std


@pytest.fixture
def grouped_file(tmp_path):
    """Small file in the PDEBench grouped layout: 4 trajectories of shape (6, 5, 7, 2)."""
    rng = np.random.default_rng(0)
    trajs = rng.normal(size=(4, 6, 5, 7, 2)).astype(np.float32)
    trajs[:, 0] *= 50.0  # a wild initial frame, as in diffusion-reaction
    path = tmp_path / "grouped.h5"
    with h5py.File(path, "w") as f:
        for i, tr in enumerate(trajs):
            f.create_group(f"{i:04d}").create_dataset("data", data=tr)
    return str(path), trajs


def test_grouped_reader_round_trip(grouped_file):
    path, trajs = grouped_file
    ds = GroupedTrajectories(path)
    assert len(ds) == 4
    np.testing.assert_array_equal(ds[2], trajs[2])
    ds.close()


def test_channel_std_matches_numpy_and_skips_initial_frame(grouped_file):
    path, trajs = grouped_file
    ds = GroupedTrajectories(path)
    idx = [0, 2, 3]
    got = channel_std(ds, idx, first_t=1)
    want = trajs[idx][:, 1:].astype(np.float64).std(axis=(0, 1, 2, 3))
    np.testing.assert_allclose(got, want, rtol=1e-6)
    # including the wild frame inflates the scale
    assert np.all(channel_std(ds, idx, first_t=0) > 5 * got)
    ds.close()


def test_channel_std_rejects_empty():
    with pytest.raises(ValueError):
        channel_std([np.zeros((3, 4, 4, 1))], [], first_t=0)
    with pytest.raises(ValueError):
        channel_std([np.zeros((3, 4, 4, 1))], [0], first_t=3)


def test_system_registry():
    assert SYSTEMS["swe"].first_valid_t == 0
    assert SYSTEMS["diff_react"].first_valid_t == 1
    assert len(SYSTEMS["diff_react"].channels) == 2
