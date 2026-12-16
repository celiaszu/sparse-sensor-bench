"""Sparse-sensor benchmark for learning physical operators."""
from .data import SYSTEMS, GroupedTrajectories, StackedVariables, SystemSpec, channel_std
from .forecast import ForecastDataset, load_split, make_splits
from .sensors import SensorConfig, add_noise, available_times, bilinear_sample, observe, place_sensors

__version__ = "0.1.0.dev0"
__all__ = [
    "SYSTEMS", "SystemSpec", "GroupedTrajectories", "StackedVariables", "channel_std",
    "ForecastDataset", "load_split", "make_splits",
    "SensorConfig", "add_noise", "available_times", "bilinear_sample", "observe", "place_sensors",
]
