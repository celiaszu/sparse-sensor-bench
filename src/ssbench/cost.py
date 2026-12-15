"""Computing-cost measurements: model size, inference time and peak GPU memory.

PyTorch is imported only when these functions are called, so the rest of the package
works without it.
"""
from __future__ import annotations

import statistics
import time


def count_parameters(model) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def time_inference(model, example_input, n_warmup: int = 5, n_runs: int = 20) -> dict:
    """Time forward passes of `model` on `example_input` (already on the right device).

    Returns median and 90th-percentile latency in milliseconds, plus peak GPU memory in MB
    when running on CUDA.
    """
    import torch

    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    model.eval()

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            model(example_input)
        sync()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            model(example_input)
            sync()
            times.append((time.perf_counter() - start) * 1000.0)

    times.sort()
    result = {
        "device": str(device),
        "median_ms": statistics.median(times),
        "p90_ms": times[min(len(times) - 1, int(0.9 * len(times)))],
        "n_runs": n_runs,
    }
    if on_cuda:
        result["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
    return result
