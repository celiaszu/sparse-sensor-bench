import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ssbench.baselines.unet import UNet2d, UNetForecaster, rasterize_sensors  # noqa: E402
from ssbench.forecast import ForecastDataset  # noqa: E402
from ssbench.sensors import SensorConfig  # noqa: E402
from ssbench.torch_dataset import TorchForecastDataset  # noqa: E402


def test_unet_shapes_including_odd_sizes():
    net = UNet2d(in_ch=5, out_ch=7, width=4, depth=3)
    for H, W in [(16, 16), (13, 21)]:
        assert net(torch.zeros(2, 5, H, W)).shape == (2, 7, H, W)


def test_rasterize_puts_values_at_nearest_cell_and_averages_shared_cells():
    coords = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]])  # last two share a cell
    values = torch.tensor([[[[1.0], [2.0], [4.0]]]])  # (B=1, k=1, n=3, C=1)
    img = rasterize_sensors(coords, values, H=5, W=7)
    assert img.shape == (1, 2, 5, 7)
    assert img[0, 0, 0, 0] == 1.0 and img[0, 0, 4, 6] == 3.0
    assert img[0, 1].sum() == 2  # two occupied cells
    assert img[0, 0].sum() == 4.0


def tiny_dataset(noise=0.0):
    trajs = list(np.random.default_rng(0).normal(size=(3, 20, 12, 12, 2)).astype(np.float32) + 1.0)
    return ForecastDataset(trajs, [0, 1], sensor_cfg=SensorConfig(n_sensors=6, noise_level=noise),
                           scale=[1.0, 0.5], lookback=4, horizon=3)


@pytest.mark.parametrize("use_sensors", [False, True])
def test_forecaster_output_shape_and_zero_init_residual(use_sensors):
    ds = TorchForecastDataset(tiny_dataset())
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
    model = UNetForecaster(4, 3, 2, scale=[1.0, 0.5], n_sensor_times=4, use_sensors=use_sensors, width=4, depth=2)
    pred = model(batch)
    assert pred.shape == batch["target"].shape
    # with the output layer zeroed, the forecast is persistence
    torch.nn.init.zeros_(model.net.out.weight)
    torch.nn.init.zeros_(model.net.out.bias)
    np.testing.assert_allclose(model(batch).detach(), batch["grid_in"][:, -1:].expand_as(pred))


def test_forecaster_can_fit_a_batch():
    torch.manual_seed(0)
    ds = TorchForecastDataset(tiny_dataset())
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
    model = UNetForecaster(4, 3, 2, scale=[1.0, 0.5], n_sensor_times=4, use_sensors=True, width=8, depth=2)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss = ((model(batch) - batch["target"]) ** 2).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
