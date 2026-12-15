"""Sparse-sensor benchmark for learning physical operators."""
from .sensors import SensorConfig, add_noise, available_times, bilinear_sample, observe, place_sensors

__version__ = "0.1.0.dev0"
__all__ = ["SensorConfig", "add_noise", "available_times", "bilinear_sample", "observe", "place_sensors"]
