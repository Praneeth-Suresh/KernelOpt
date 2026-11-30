import copy
import json

import pytest

from kernelopt import cases as case_registry
from kernelopt.regression import (
    IMPROVEMENT,
    INCORRECT,
    NOISY,
    REGRESSION,
    UNCHANGED,
    compare,
    main,
    render_comparison_markdown,
    render_run_markdown,
    run,
)


@pytest.fixture(scope="module")
def measured():
    return run("cpu", warmup=1, repeats=5)


@pytest.fixture
def baseline(measured):
    """A real report whose latency samples are replaced by a stable synthetic
    distribution, so gate decisions in tests do not depend on host noise."""
    report = copy.deepcopy(measured)
    for index, result in enumerate(report["results"]):
        samples = [100.0 * (index + 1) + (i % 4) for i in range(40)]
        result["implementation"]["samples_us"] = samples
        result["implementation"]["median_us"] = sorted(samples)[20]
    return report


def _scale(report, name, factor):
    for result in report["results"]:
        if result["name"] == name:
            stats = result["implementation"]
            stats["median_us"] *= factor
            stats["samples_us"] = [sample * factor for sample in stats["samples_us"]]
    return report


def test_cpu_regression_run_records_both_implementations(measured):
    assert measured["environment"]["device"] == "cpu"
    assert {result["name"] for result in measured["results"]} == {"rms_norm", "rotary_embedding"}
    assert all(result["correctness"]["passed"] for result in measured["results"])
    for result in measured["results"]:
        assert result["implementation"]["median_us"] > 0
        assert len(result["implementation"]["samples_us"]) == 5
        assert result["speedup_vs_reference"] > 0


def test_every_registered_case_is_correct_on_cpu():
    report = run("cpu", cases=["all"], warmup=0, repeats=2)
    assert [result["name"] for result in report["results"]] == list(case_registry.REGISTRY)
    failing = [result["name"] for result in report["results"] if not result["correctness"]["passed"]]
    assert not failing


def test_case_inputs_do_not_depend_on_selection():
    import torch

    device = torch.device("cpu")
    alone = case_registry.build(("row_softmax",), device, seed=7)[0].reference()
    together = {case.name: case for case in case_registry.build(tuple(case_registry.REGISTRY), device, seed=7)}
    torch.testing.assert_close(alone, together["row_softmax"].reference())


def test_unknown_case_is_rejected():
    with pytest.raises(ValueError, match="unknown regression case"):
        run("cpu", cases=["nope"], warmup=0, repeats=2)


def test_compare_passes_within_threshold(baseline):
    comparison = compare(baseline, copy.deepcopy(baseline), threshold_percent=5)

    assert comparison["passed"]
    assert all(result["percent_change"] == 0 for result in comparison["results"])
    assert all(result["verdict"] == UNCHANGED for result in comparison["results"])


def test_compare_rejects_incompatible_environment(baseline):
    current = copy.deepcopy(baseline)
    current["environment"]["torch"] = "different"

    with pytest.raises(ValueError, match="environments are incompatible.*torch"):
        compare(baseline, current, threshold_percent=5)


def test_compare_rejects_incompatible_configuration(baseline):
    current = copy.deepcopy(baseline)
    current["configuration"]["seed"] += 1

    with pytest.raises(ValueError, match="configurations are incompatible"):
        compare(baseline, current, threshold_percent=5)


def test_compare_rejects_old_schema(baseline):
    old = copy.deepcopy(baseline)
    old["schema_version"] = 1

    with pytest.raises(ValueError, match="regenerate"):
        compare(old, baseline, threshold_percent=5)


def test_compare_fails_latency_regression_and_correctness_failure(baseline):
    current = _scale(copy.deepcopy(baseline), "rms_norm", 1.2)
    current["results"][1]["correctness"]["passed"] = False

    comparison = compare(baseline, current, threshold_percent=5)

    assert not comparison["passed"]
    verdicts = {result["name"]: result["verdict"] for result in comparison["results"]}
    assert verdicts == {"rms_norm": REGRESSION, "rotary_embedding": INCORRECT}
    low, high = comparison["results"][0]["change_ci_percent"]
    assert 0 < low <= high


def test_compare_reports_improvement(baseline):
    current = _scale(copy.deepcopy(baseline), "rms_norm", 0.5)

    comparison = compare(baseline, current, threshold_percent=5)

    assert comparison["passed"]
    assert comparison["results"][0]["verdict"] == IMPROVEMENT


def _noisy_pair():
    """Two reports whose medians differ by 10% but whose samples overlap heavily."""
    template = {
        "schema_version": 2,
        "git_revision": "abc",
        "environment": {"device": "cpu", "torch": "x"},
        "configuration": {"cases": ["case"], "warmup": 0, "repeats": 6, "seed": 0},
    }

    def report(samples):
        ordered = sorted(samples)
        median = (ordered[2] + ordered[3]) / 2
        return {
            **copy.deepcopy(template),
            "results": [
                {
                    "name": "case",
                    "shape": [1],
                    "dtype": "torch.float32",
                    "correctness": {"passed": True},
                    "implementation": {"median_us": median, "samples_us": samples, "mad_percent": 0.0},
                }
            ],
        }

    return report([10, 30, 90, 100, 170, 190]), report([10, 30, 100, 109, 170, 190])


def test_compare_treats_overlapping_samples_as_noise():
    old, new = _noisy_pair()
    comparison = compare(old, new, threshold_percent=5)
    result = comparison["results"][0]

    assert result["percent_change"] > 5
    assert result["verdict"] == NOISY
    assert comparison["passed"]

    strict = compare(old, new, threshold_percent=5, require_significance=False)
    assert strict["results"][0]["verdict"] == REGRESSION
    assert not strict["passed"]


def test_markdown_renderers(baseline):
    run_md = render_run_markdown(baseline)
    assert "| `rms_norm` |" in run_md

    comparison = compare(baseline, _scale(copy.deepcopy(baseline), "rms_norm", 1.5), threshold_percent=5)
    comparison_md = render_comparison_markdown(comparison)
    assert "FAIL" in comparison_md
    assert "regression" in comparison_md


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    base = tmp_path / "baseline.json"
    args = ["--device", "cpu", "--warmup", "1", "--repeats", "3"]

    assert main(["baseline", *args, "--output", str(base), "--cases", "vector_add"]) == 0
    assert main(["compare", "--baseline", str(base), "--current", str(base), "--cases", "vector_add"]) == 0

    slowed = _scale(json.loads(base.read_text()), "vector_add", 2.0)
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(slowed))
    markdown = tmp_path / "out.md"
    assert (
        main(
            [
                "compare",
                "--baseline", str(base),
                "--current", str(candidate),
                "--markdown", str(markdown),
                "--no-significance",  # real 3-sample CPU timings are too noisy to gate on
                "--output", str(tmp_path / "result.json"),
            ]
        )
        == 1
    )
    assert "regression" in markdown.read_text()
    assert json.loads((tmp_path / "result.comparison.json").read_text())["passed"] is False
    assert "KernelOpt regression check" in summary.read_text()

    assert main(["compare", "--baseline", str(tmp_path / "missing.json"), "--current", str(base)]) == 2
    assert main(["list"]) == 0
    assert "rotary_embedding" in capsys.readouterr().out
