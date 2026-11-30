import copy

import pytest

from kernelopt.regression import compare, run


def test_cpu_regression_run_records_both_implementations():
    report = run("cpu", warmup=1, repeats=2)

    assert report["environment"]["device"] == "cpu"
    assert {result["name"] for result in report["results"]} == {"rms_norm", "rotary_embedding"}
    assert all(result["correctness"]["passed"] for result in report["results"])
    assert all(result["implementation"]["median_us"] > 0 for result in report["results"])


def test_compare_passes_within_threshold():
    baseline = run("cpu", warmup=1, repeats=2)
    current = copy.deepcopy(baseline)
    comparison = compare(baseline, current, threshold_percent=5)

    assert comparison["passed"]
    assert all(result["percent_change"] == 0 for result in comparison["results"])


def test_compare_rejects_incompatible_environment():
    baseline = run("cpu", warmup=1, repeats=2)
    current = copy.deepcopy(baseline)
    current["environment"]["torch"] = "different"

    with pytest.raises(ValueError, match="environments are incompatible"):
        compare(baseline, current, threshold_percent=5)


def test_compare_rejects_incompatible_configuration():
    baseline = run("cpu", warmup=1, repeats=2)
    current = copy.deepcopy(baseline)
    current["configuration"]["seed"] += 1

    with pytest.raises(ValueError, match="configurations are incompatible"):
        compare(baseline, current, threshold_percent=5)


def test_compare_fails_latency_regression_and_correctness_failure():
    baseline = run("cpu", warmup=1, repeats=2)
    current = copy.deepcopy(baseline)
    current["results"][0]["implementation"]["median_us"] = (
        baseline["results"][0]["implementation"]["median_us"] * 1.2
    )
    current["results"][1]["correctness"]["passed"] = False

    comparison = compare(baseline, current, threshold_percent=5)

    assert not comparison["passed"]
    assert not comparison["results"][0]["passed"]
    assert not comparison["results"][1]["passed"]
