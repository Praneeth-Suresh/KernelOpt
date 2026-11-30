"""Latency sampling and noise-aware comparison statistics."""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable

import torch


@dataclass
class Statistics:
    mean_us: float
    median_us: float
    p95_us: float
    min_us: float
    max_us: float
    stdev_us: float
    # Relative median absolute deviation: a robust per-run noise estimate.
    mad_percent: float
    samples_us: list[float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _percentile(ordered: list[float], fraction: float) -> float:
    """Linear-interpolated percentile of an already sorted list."""
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(samples: list[float]) -> Statistics:
    if not samples:
        raise ValueError("cannot summarize an empty sample set")
    ordered = sorted(samples)
    median = _percentile(ordered, 0.5)
    mad = statistics.median(abs(sample - median) for sample in samples)
    return Statistics(
        mean_us=statistics.fmean(samples),
        median_us=median,
        p95_us=_percentile(ordered, 0.95),
        min_us=ordered[0],
        max_us=ordered[-1],
        stdev_us=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        mad_percent=(mad / median * 100) if median else 0.0,
        samples_us=list(samples),
    )


def measure(fn: Callable[[], object], device: torch.device, warmup: int, repeats: int) -> Statistics:
    """Time ``fn`` per call in microseconds.

    On CUDA each sample is bracketed by CUDA events so that the measurement is
    of device execution rather than host-side launch jitter; on CPU it uses
    ``perf_counter``.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    for _ in range(max(warmup, 0)):
        fn()
    samples: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        pairs = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(repeats)
        ]
        for start, end in pairs:
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize(device)
        samples = [start.elapsed_time(end) * 1000.0 for start, end in pairs]
    else:
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1_000_000)
    return summarize(samples)


def bootstrap_change_ci(
    baseline: list[float],
    current: list[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap confidence interval for the percent change in median latency.

    Deterministic for a fixed seed so that CI decisions are reproducible from the
    saved JSON reports.
    """
    if not baseline or not current:
        raise ValueError("bootstrap needs non-empty sample sets")
    rng = random.Random(seed)
    changes = []
    for _ in range(resamples):
        old = statistics.median(rng.choices(baseline, k=len(baseline)))
        new = statistics.median(rng.choices(current, k=len(current)))
        changes.append((new - old) / old * 100 if old else 0.0)
    changes.sort()
    tail = (1 - confidence) / 2
    return _percentile(changes, tail), _percentile(changes, 1 - tail)
