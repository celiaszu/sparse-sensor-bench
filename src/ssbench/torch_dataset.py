"""PyTorch view of `ForecastDataset`. Needs the optional extra: pip install -e ".[torch]".

Arrays keep the (time, H, W, C) layout of `ForecastDataset`; permute in the model if it wants
channels first. Call `set_epoch(epoch)` at the start of each training epoch so training noise
changes between epochs.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .forecast import ForecastDataset


class TorchForecastDataset(Dataset):
    def __init__(self, base: ForecastDataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def __getitem__(self, k: int) -> dict:
        out = {}
        for key, v in self.base[k].items():
            out[key] = torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else torch.tensor(v)
        return out
