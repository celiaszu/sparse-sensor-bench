"""U-Net forecasting baseline. Needs PyTorch.

Input: the lookback frames, upsampled from the coarse grid to the target resolution (and
optionally the sensor readings drawn onto the fine grid), stacked as image channels. Output:
all horizon frames at once, predicted as changes from the upsampled last observed frame, which
keeps the network from having to reproduce the field's mean level.

Normalization uses each example's mean over the lookback window and the dataset-level
per-channel scale from the split file, so the network sees values of order 1 on every system.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(min(8, cout), cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(min(8, cout), cout), nn.GELU(),
    )


class UNet2d(nn.Module):
    """Plain U-Net: `depth` downsampling steps, channel width doubling at each step."""

    def __init__(self, in_ch: int, out_ch: int, width: int = 32, depth: int = 3):
        super().__init__()
        chs = [width * 2**i for i in range(depth + 1)]
        self.inc = _block(in_ch, chs[0])
        self.down = nn.ModuleList(_block(chs[i], chs[i + 1]) for i in range(depth))
        self.up = nn.ModuleList(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(_block(2 * chs[i], chs[i]) for i in reversed(range(depth)))
        self.out = nn.Conv2d(chs[0], out_ch, 1)
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        m = 2**self.depth
        pad_h, pad_w = (-H) % m, (-W) % m  # allow sizes not divisible by 2**depth
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        skips = [self.inc(x)]
        for down in self.down:
            skips.append(down(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return self.out(h)[..., :H, :W]


def rasterize_sensors(coords: torch.Tensor, values: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Draw sensor readings onto the grid at their nearest grid cell.

    coords (B, n, 2) in [0, 1]^2, values (B, k, n, C) -> (B, k*C + 1, H, W): one image per
    reading time and channel, plus a mask of the occupied cells. Sensors that share a cell
    are averaged.
    """
    B, k, n, C = values.shape
    j = torch.round(coords[..., 0] * (W - 1)).long().clamp(0, W - 1)
    i = torch.round(coords[..., 1] * (H - 1)).long().clamp(0, H - 1)
    flat = (i * W + j)  # (B, n)
    img = values.new_zeros(B, k * C, H * W)
    cnt = values.new_zeros(B, 1, H * W)
    v = values.permute(0, 1, 3, 2).reshape(B, k * C, n)
    img.scatter_add_(2, flat[:, None, :].expand(-1, k * C, -1), v)
    cnt.scatter_add_(2, flat[:, None, :], torch.ones_like(flat, dtype=values.dtype)[:, None, :])
    img = img / cnt.clamp(min=1)
    mask = (cnt > 0).to(values.dtype)
    return torch.cat([img, mask], dim=1).reshape(B, k * C + 1, H, W)


class UNetForecaster(nn.Module):
    """Wraps UNet2d with normalization, optional sensor channels and the residual output.

    forward(batch) takes the tensors of a ForecastDataset batch and returns the forecast
    at grid_factor times the resolution of batch["grid_in"]: (B, horizon, H, W, C).
    """

    def __init__(self, lookback: int, horizon: int, channels: int, scale, n_sensor_times: int = 0,
                 use_sensors: bool = False, width: int = 32, depth: int = 3, grid_factor: int = 1):
        super().__init__()
        self.lookback, self.horizon, self.channels = lookback, horizon, channels
        self.use_sensors = use_sensors
        self.grid_factor = grid_factor
        in_ch = lookback * channels + (n_sensor_times * channels + 1 if use_sensors else 0)
        self.net = UNet2d(in_ch, horizon * channels, width=width, depth=depth)
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).reshape(channels))

    def forward(self, batch: dict) -> torch.Tensor:
        g = batch["grid_in"]  # (B, L, h, w, C), coarse
        B, L, h, w, C = g.shape
        H, W = h * self.grid_factor, w * self.grid_factor
        mu = g.mean(dim=(1, 2, 3), keepdim=True)  # per example and channel
        x = ((g - mu) / self.scale).permute(0, 1, 4, 2, 3).reshape(B, L * C, h, w)
        if self.grid_factor > 1:
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        last = x[:, (L - 1) * C:]  # upsampled last frame, normalized: (B, C, H, W)
        if self.use_sensors:
            sv = (batch["sensor_values"] - mu[:, :, 0]) / self.scale  # (B, k, n, C)
            x = torch.cat([x, rasterize_sensors(batch["sensor_coords"], sv, H, W)], dim=1)
        delta = self.net(x).reshape(B, self.horizon, C, H, W)
        out = (last[:, None] + delta).permute(0, 1, 3, 4, 2)  # (B, horizon, H, W, C)
        return mu + out * self.scale
