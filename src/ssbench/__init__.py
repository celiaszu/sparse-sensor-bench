"""Sparse-sensor benchmark for learning physical operators."""
from .data import SYSTEMS, GroupedTrajectories, StackedVariables, SystemSpec, channel_std
from .sensors import SensorConfig, add_noise, available_times, bilinear_sample, observe, place_sensors

__version__ = "0.1.0.dev0"
__all__ = ["SYSTEMS", "GroupedTrajectories", "StackedVariables", "SystemSpec", "channel_std",
           "SensorConfig", "add_noise", "available_times", "bilinear_sample", "observe", "place_sensors"]
