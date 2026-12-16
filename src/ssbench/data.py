"""Readers for PDEBench HDF5 files.

PDEBench (Takamoto et al., NeurIPS 2022 Datasets and Benchmarks) ships its 2D data in two
layouts. Both readers below open the file lazily and return one trajectory at a time as a
float32 array of shape (T, H, W, C), the format used by `ssbench.sensors`.

Run `python scripts/inspect_h5.py <file>` first to confirm a file's layout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import h5py
import numpy as np


@dataclass(frozen=True)
class SystemSpec:
    """Fixed facts about one benchmark system.

    first_valid_t  earliest time index usable in a forecast window or in the noise scale;
                   1 when the stored initial frame is not a physical state
    domain         physical (x_min, x_max, y_min, y_max) of the grid; sensor coordinates are
                   always given in [0, 1]^2 relative to the grid, so this is informational
    t_range        physical (t_start, t_end) of the stored time axis
    """
    file: str
    channels: tuple[str, ...]
    first_valid_t: int
    domain: tuple[float, float, float, float]
    t_range: tuple[float, float]


SYSTEMS: dict[str, SystemSpec] = {
    # Dam break; t=0 is the physical initial state.
    "swe": SystemSpec(file="2D_rdb_NA_NA.h5", channels=("h",), first_valid_t=0,
                      domain=(-2.5, 2.5, -2.5, 2.5), t_range=(0.0, 1.0)),
    # Initial frame is unit-variance white noise (std ~1.0) that diffusion smooths to
    # std ~0.1 by t=1, so it is excluded from windows and from the noise scale.
    "diff_react": SystemSpec(file="2D_diff-react_NA_NA.h5", channels=("u", "v"), first_valid_t=1,
                             domain=(-1.0, 1.0, -1.0, 1.0), t_range=(0.0, 5.0)),
}


def channel_std(dataset: Sequence[np.ndarray], indices: Iterable[int], first_t: int = 0) -> np.ndarray:
    """Pooled per-channel standard deviation over trajectories `indices`, time steps >= first_t.

    This is the protocol's noise scale: compute it once on the training trajectories and pass
    it to every `observe` call, so a given noise level means the same thing for every
    trajectory. Trajectories are read one at a time; sums are kept in float64.
    """
    n = 0
    s = s2 = None
    for i in indices:
        x = np.asarray(dataset[i][first_t:], dtype=np.float64)
        x = x.reshape(-1, x.shape[-1])
        if s is None:
            s = np.zeros(x.shape[1])
            s2 = np.zeros(x.shape[1])
        n += x.shape[0]
        s += x.sum(axis=0)
        s2 += np.square(x).sum(axis=0)
    if n == 0:
        raise ValueError("no data: indices is empty or first_t is past the end of the trajectories")
    mean = s / n
    return np.sqrt(np.maximum(s2 / n - mean**2, 0.0))


class GroupedTrajectories:
    """Layout with one HDF5 group per trajectory, each holding a `data` array (T, H, W, C).

    Used by PDEBench 2D shallow-water (2D_rdb_NA_NA.h5) and
    2D diffusion-reaction (2D_diff-react_NA_NA.h5).
    """

    def __init__(self, path: str, data_key: str = "data"):
        self.path = path
        self.data_key = data_key
        self._f = h5py.File(path, "r")
        self.keys = sorted(k for k in self._f.keys() if isinstance(self._f[k], h5py.Group))

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int) -> np.ndarray:
        arr = np.asarray(self._f[self.keys[i]][self.data_key], dtype=np.float32)
        return arr if arr.ndim == 4 else arr[..., None]

    def close(self):
        self._f.close()


class StackedVariables:
    """Layout with one array per physical variable, each of shape (N, T, H, W).

    Used by PDEBench 2D compressible CFD files (variables such as density, pressure, Vx, Vy).
    The variables are stacked as channels in the order given.
    """

    def __init__(self, path: str, variables: list[str]):
        self.path = path
        self.variables = list(variables)
        self._f = h5py.File(path, "r")
        shapes = {v: self._f[v].shape for v in self.variables}
        if len({s for s in shapes.values()}) != 1:
            raise ValueError(f"variables have different shapes: {shapes}")
        self._n = shapes[self.variables[0]][0]

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> np.ndarray:
        return np.stack([np.asarray(self._f[v][i], dtype=np.float32) for v in self.variables], axis=-1)

    def close(self):
        self._f.close()
