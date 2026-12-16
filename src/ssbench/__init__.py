"""Sparse-sensor benchmark for learning physical operators."""
from .data import SYSTEMS, GroupedTrajectories, StackedVariables, SystemSpec, channel_std
from .forecast import ForecastDataset, load_split, make_splits
from .metrics import ErrorAccumulator, evaluate, relative_l2, scaled_rmse, summarize_runs
from .sensors import SensorConfig, add_noise, available_times, bilinear_sample, observe, place_sensors

__version__ = "0.1.0.dev0"
__all__ = [
    "SYSTEMS", "SystemSpec", "GroupedTrajectories", "StackedVariables", "channel_std",
    "ForecastDataset", "load_split", "make_splits",
    "ErrorAccumulator", "evaluate", "relative_l2", "scaled_rmse", "summarize_runs",
    "SensorConfig", "add_noise", "available_times", "bilinear_sample", "observe", "place_sensors",
]
