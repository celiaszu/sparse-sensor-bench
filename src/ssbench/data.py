"""Readers for PDEBench HDF5 files.

PDEBench (Takamoto et al., NeurIPS 2022 Datasets and Benchmarks) ships its 2D data in two
layouts. Both readers below open the file lazily and return one trajectory at a time as a
float32 array of shape (T, H, W, C), the format used by `ssbench.sensors`.

Run `python scripts/inspect_h5.py <file>` first to confirm a file's layout.
"""
from __future__ import annotations

import h5py
import numpy as np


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
