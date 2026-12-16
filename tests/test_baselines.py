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
    np.testing.assert_allclose(model(batch).detach(), batch["grid_in"][:, -1:].expand_as(pred), atol=1e-5)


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


def test_numpy_upsample_matches_torch_bilinear():
    from ssbench.forecast import upsample
    g = np.random.default_rng(0).normal(size=(2, 3, 5, 7, 2))
    want = torch.nn.functional.interpolate(torch.from_numpy(g).permute(0, 1, 4, 2, 3).reshape(2, 6, 5, 7),
                                           scale_factor=4, mode="bilinear", align_corners=False)
    want = want.reshape(2, 3, 2, 20, 28).permute(0, 1, 3, 4, 2).numpy()
    np.testing.assert_allclose(upsample(g, 4), want, atol=1e-12)


def test_forecaster_with_coarse_grid():
    from ssbench.forecast import upsample
    trajs = list(np.random.default_rng(0).normal(size=(3, 20, 16, 16, 2)).astype(np.float32) + 1.0)
    base = ForecastDataset(trajs, [0, 1], sensor_cfg=SensorConfig(n_sensors=6), scale=[1.0, 0.5],
                           lookback=4, horizon=3, grid_factor=4)
    batch = next(iter(torch.utils.data.DataLoader(TorchForecastDataset(base), batch_size=2)))
    assert batch["grid_in"].shape == (2, 4, 4, 4, 2)
    model = UNetForecaster(4, 3, 2, scale=[1.0, 0.5], n_sensor_times=4, use_sensors=True, width=4, depth=2,
                           grid_factor=4)
    pred = model(batch)
    assert pred.shape == batch["target"].shape == (2, 3, 16, 16, 2)
    # zeroed output layer -> persistence of the upsampled last coarse frame
    torch.nn.init.zeros_(model.net.out.weight)
    torch.nn.init.zeros_(model.net.out.bias)
    want = upsample(batch["grid_in"][:, -1:].numpy().astype(np.float64), 4)
    np.testing.assert_allclose(model(batch).detach().numpy(), np.broadcast_to(want, pred.shape), atol=1e-5)
