import pytest
import torch

from kernelopt.stats import bootstrap_change_ci, measure, summarize


def test_summarize_basic_statistics():
    stats = summarize([1.0, 2.0, 3.0, 4.0, 100.0])

    assert stats.median_us == 3.0
    assert stats.min_us == 1.0
    assert stats.max_us == 100.0
    assert stats.mad_percent == pytest.approx(1 / 3 * 100)
    assert stats.p95_us == pytest.approx(80.8)


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


def test_measure_cpu_returns_requested_samples():
    calls = []
    stats = measure(lambda: calls.append(1), torch.device("cpu"), warmup=2, repeats=4)

    assert len(calls) == 6
    assert len(stats.samples_us) == 4
    assert stats.min_us >= 0


def test_bootstrap_is_deterministic_and_brackets_true_change():
    baseline = [100.0 + (i % 5) for i in range(50)]
    current = [sample * 1.2 for sample in baseline]

    first = bootstrap_change_ci(baseline, current)
    second = bootstrap_change_ci(baseline, current)

    assert first == second
    low, high = first
    assert low <= 20 <= high + 1e-9
    assert low > 10


def test_bootstrap_identical_samples_has_zero_interval():
    samples = [5.0, 6.0, 7.0]
    low, high = bootstrap_change_ci(samples, samples)
    assert low <= 0 <= high
