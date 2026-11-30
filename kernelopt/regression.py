"""GPU inference regression checks for the implemented KernelOpt kernels.

Usage (also available as the ``kernelopt`` console script)::

    kernelopt list
    kernelopt baseline --device cuda --output baseline.json
    kernelopt compare  --device cuda --baseline baseline.json --output candidate.json
    kernelopt compare  --baseline baseline.json --current candidate.json   # offline

Exit codes: 0 pass, 1 correctness or latency gate failed, 2 invalid invocation
or incompatible reports.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import cases as case_registry
from .stats import bootstrap_change_ci, measure

SCHEMA_VERSION = 2
DEFAULT_CASES = case_registry.DEFAULT_CASES
DEFAULT_WARMUP = 25
DEFAULT_REPEATS = 100
DEFAULT_THRESHOLD_PERCENT = 5.0
DEFAULT_CONFIDENCE = 0.95

# Verdicts, ordered from worst to best for summaries.
INCORRECT = "incorrect"
REGRESSION = "regression"
NOISY = "within-noise"
UNCHANGED = "unchanged"
IMPROVEMENT = "improvement"
_FAILING = {INCORRECT, REGRESSION}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _triton_version() -> str | None:
    try:
        import triton
    except ImportError:
        return None
    return getattr(triton, "__version__", "unknown")


def _environment(device: torch.device) -> dict[str, object]:
    cuda = torch.cuda.is_available() and device.type == "cuda"
    properties = torch.cuda.get_device_properties(device) if cuda else None
    return {
        "device": str(device),
        "device_name": properties.name if properties else platform.machine(),
        "compute_capability": [properties.major, properties.minor] if properties else None,
        "driver_version": torch._C._cuda_getDriverVersion() if cuda else None,
        "cuda_runtime": torch.version.cuda if cuda else None,
        "torch": torch.__version__,
        "triton": _triton_version() if cuda else None,
        "python": platform.python_version(),
    }


def _git_revision() -> str:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL, check=False
        ).returncode
        return f"{revision}-dirty" if dirty else revision
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def _environment_key(environment: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in environment.items() if key != "device"}


def _correctness(case: case_registry.Case) -> dict[str, object]:
    with torch.no_grad():
        expected = case.reference()
        actual = case.implementation()
    if actual.shape != expected.shape:
        return {
            "passed": False,
            "reason": f"shape mismatch: {list(actual.shape)} vs reference {list(expected.shape)}",
        }
    difference = (actual.float() - expected.float()).abs()
    relative = difference / expected.float().abs().clamp_min(1e-8)
    if case.tolerance:
        rtol, atol = case.tolerance
    elif actual.dtype in (torch.float16, torch.bfloat16):
        rtol = atol = 5e-2
    else:
        rtol = atol = 1e-5
    finite = bool(torch.isfinite(actual).all().item())
    return {
        "passed": finite
        and bool(torch.allclose(actual.float(), expected.float(), rtol=rtol, atol=atol)),
        "finite": finite,
        "max_abs_error": float(difference.max().item()) if difference.numel() else 0.0,
        "max_relative_error": float(relative.max().item()) if relative.numel() else 0.0,
        "rtol": rtol,
        "atol": atol,
    }


def run(
    device_name: str,
    cases: tuple[str, ...] | list[str] | None = DEFAULT_CASES,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    seed: int = 1234,
) -> dict[str, object]:
    """Measure the selected cases and return a JSON-serialisable run report."""
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    if repeats < 2:
        raise ValueError("repeats must be at least 2 for latency statistics")
    names = case_registry.resolve(cases)
    device = torch.device(device_name)
    results = []
    for case in case_registry.build(names, device, seed):
        correctness = _correctness(case)
        with torch.no_grad():
            reference_stats = measure(case.reference, device, warmup, repeats)
            implementation_stats = measure(case.implementation, device, warmup, repeats)
        results.append(
            {
                "name": case.name,
                "shape": list(case.shape),
                "dtype": str(case.dtype),
                "correctness": correctness,
                "reference": reference_stats.to_dict(),
                "implementation": implementation_stats.to_dict(),
                "speedup_vs_reference": reference_stats.median_us / implementation_stats.median_us,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "environment": _environment(device),
        "configuration": {"cases": list(names), "warmup": warmup, "repeats": repeats, "seed": seed},
        "results": results,
    }


def _check_compatible(baseline: dict[str, object], current: dict[str, object]) -> None:
    for label, report in (("baseline", baseline), ("current", current)):
        if report.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"{label} report has schema version {report.get('schema_version')!r}, expected "
                f"{SCHEMA_VERSION}; regenerate it with `kernelopt baseline`"
            )
    old_env, new_env = _environment_key(baseline["environment"]), _environment_key(current["environment"])
    if old_env != new_env:
        differing = sorted(key for key in old_env.keys() | new_env.keys() if old_env.get(key) != new_env.get(key))
        details = "; ".join(f"{key}: {old_env.get(key)!r} -> {new_env.get(key)!r}" for key in differing)
        raise ValueError(f"baseline and current environments are incompatible ({details})")
    if baseline["configuration"] != current["configuration"]:
        raise ValueError(
            "baseline and current benchmark configurations are incompatible "
            f"({baseline['configuration']} vs {current['configuration']})"
        )


def compare(
    baseline: dict[str, object],
    current: dict[str, object],
    threshold_percent: float = DEFAULT_THRESHOLD_PERCENT,
    confidence: float = DEFAULT_CONFIDENCE,
    require_significance: bool = True,
) -> dict[str, object]:
    """Compare two run reports.

    A case fails when its implementation is incorrect, or when its median
    latency grew by more than ``threshold_percent`` *and* (with
    ``require_significance``) the bootstrap confidence interval of that change
    lies entirely above zero. Changes past the threshold that are not
    distinguishable from run-to-run noise are reported as ``within-noise``.
    """
    if threshold_percent < 0:
        raise ValueError("threshold must be non-negative")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    _check_compatible(baseline, current)
    baseline_results = {result["name"]: result for result in baseline["results"]}
    current_results = {result["name"]: result for result in current["results"]}
    if set(baseline_results) != set(current_results):
        raise ValueError("baseline and current case sets are incompatible")

    comparisons = []
    for name, result in current_results.items():
        old = baseline_results[name]
        if old["shape"] != result["shape"] or old["dtype"] != result["dtype"]:
            raise ValueError(f"baseline and current inputs differ for {name}")
        old_latency = old["implementation"]["median_us"]
        new_latency = result["implementation"]["median_us"]
        change = (new_latency - old_latency) / old_latency * 100
        old_samples = old["implementation"].get("samples_us") or []
        new_samples = result["implementation"].get("samples_us") or []
        ci = (
            bootstrap_change_ci(old_samples, new_samples, confidence=confidence)
            if old_samples and new_samples
            else None
        )
        significant_slowdown = ci[0] > 0 if ci else True
        significant_speedup = ci[1] < 0 if ci else True
        if not result["correctness"]["passed"]:
            verdict = INCORRECT
        elif change > threshold_percent:
            verdict = REGRESSION if (significant_slowdown or not require_significance) else NOISY
        elif change < -threshold_percent and significant_speedup:
            verdict = IMPROVEMENT
        else:
            verdict = UNCHANGED
        comparisons.append(
            {
                "name": name,
                "verdict": verdict,
                "passed": verdict not in _FAILING,
                "baseline_median_us": old_latency,
                "current_median_us": new_latency,
                "percent_change": change,
                "change_ci_percent": list(ci) if ci else None,
                "baseline_noise_percent": old["implementation"].get("mad_percent"),
                "current_noise_percent": result["implementation"].get("mad_percent"),
                "speedup_vs_reference": result.get("speedup_vs_reference"),
                "threshold_percent": threshold_percent,
                "correctness": result["correctness"],
            }
        )
    order = {name: index for index, name in enumerate(current["configuration"]["cases"])}
    comparisons.sort(key=lambda item: order.get(item["name"], len(order)))
    return {
        "passed": all(item["passed"] for item in comparisons),
        "threshold_percent": threshold_percent,
        "confidence": confidence,
        "require_significance": require_significance,
        "baseline_revision": baseline.get("git_revision"),
        "current_revision": current.get("git_revision"),
        "environment": current["environment"],
        "results": comparisons,
    }


# --------------------------------------------------------------------------- output


_CPU_NOTE = (
    "\n_CPU runs use the PyTorch fallback for both reference and implementation; "
    "they validate the harness and correctness, not kernel performance._\n"
)


def _cpu_note(environment: dict[str, object]) -> str:
    return _CPU_NOTE if str(environment.get("device", "")).startswith("cpu") else ""


_ICONS = {INCORRECT: "❌", REGRESSION: "🔺", NOISY: "〰️", UNCHANGED: "✅", IMPROVEMENT: "🚀"}


def _environment_line(environment: dict[str, object]) -> str:
    parts = [str(environment.get("device_name"))]
    for key in ("cuda_runtime", "driver_version", "torch", "triton", "python"):
        if environment.get(key) is not None:
            parts.append(f"{key}={environment[key]}")
    return ", ".join(parts)


def render_run_markdown(report: dict[str, object]) -> str:
    lines = [
        "## KernelOpt run",
        "",
        f"`{_environment_line(report['environment'])}` at `{report['git_revision'][:12]}`",
        "",
        "| Case | Shape | dtype | Correct | Median (µs) | p95 (µs) | Noise | vs PyTorch |",
        "| --- | --- | --- | :---: | ---: | ---: | ---: | ---: |",
    ]
    for result in report["results"]:
        stats = result["implementation"]
        lines.append(
            f"| `{result['name']}` | {result['shape']} | {result['dtype'].replace('torch.', '')} | "
            f"{'✅' if result['correctness']['passed'] else '❌'} | {stats['median_us']:.2f} | "
            f"{stats['p95_us']:.2f} | ±{stats['mad_percent']:.1f}% | "
            f"{result['speedup_vs_reference']:.2f}× |"
        )
    return "\n".join(lines) + "\n" + _cpu_note(report["environment"])


def render_comparison_markdown(comparison: dict[str, object]) -> str:
    status = "✅ PASS" if comparison["passed"] else "❌ FAIL"
    lines = [
        f"## KernelOpt regression check: {status}",
        "",
        f"`{_environment_line(comparison['environment'])}` · threshold "
        f"{comparison['threshold_percent']:.1f}% · {comparison['confidence'] * 100:.0f}% bootstrap CI · "
        f"`{str(comparison['baseline_revision'])[:12]}` → `{str(comparison['current_revision'])[:12]}`",
        "",
        "| | Case | Baseline (µs) | Current (µs) | Change | CI | Verdict |",
        "| :---: | --- | ---: | ---: | ---: | :---: | --- |",
    ]
    for result in comparison["results"]:
        ci = result["change_ci_percent"]
        ci_text = f"[{ci[0]:+.1f}%, {ci[1]:+.1f}%]" if ci else "n/a"
        lines.append(
            f"| {_ICONS[result['verdict']]} | `{result['name']}` | {result['baseline_median_us']:.2f} | "
            f"{result['current_median_us']:.2f} | {result['percent_change']:+.2f}% | {ci_text} | "
            f"{result['verdict']} |"
        )
    failures = [result for result in comparison["results"] if result["verdict"] == INCORRECT]
    for result in failures:
        correctness = result["correctness"]
        reason = correctness.get("reason") or (
            f"max abs error {correctness.get('max_abs_error', float('nan')):.3g} "
            f"(atol {correctness.get('atol')}, rtol {correctness.get('rtol')})"
        )
        lines.append(f"\n**{result['name']}** is incorrect: {reason}.")
    return "\n".join(lines) + "\n" + _cpu_note(comparison["environment"])


def _print_run(report: dict[str, object]) -> None:
    print(f"Environment: {_environment_line(report['environment'])}")
    width = max((len(result["name"]) for result in report["results"]), default=0)
    for result in report["results"]:
        stats = result["implementation"]
        print(
            f"  {result['name']:<{width}}  {str(result['shape']):<20} "
            f"median {stats['median_us']:9.2f} us  p95 {stats['p95_us']:9.2f} us  "
            f"noise ±{stats['mad_percent']:4.1f}%  {result['speedup_vs_reference']:5.2f}x vs PyTorch  "
            f"{'PASS' if result['correctness']['passed'] else 'FAIL'}"
        )


def _print_comparison(comparison: dict[str, object]) -> None:
    width = max((len(result["name"]) for result in comparison["results"]), default=0)
    for result in comparison["results"]:
        ci = result["change_ci_percent"]
        ci_text = f" CI [{ci[0]:+.1f}%, {ci[1]:+.1f}%]" if ci else ""
        print(
            f"  {result['name']:<{width}}  {result['percent_change']:+7.2f}%{ci_text}  "
            f"-> {result['verdict'].upper()}"
        )
    print(f"Result: {'PASS' if comparison['passed'] else 'FAIL'} "
          f"(threshold {comparison['threshold_percent']:.2f}%)")


def _write_json(report: dict[str, object], path: Path | None) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _emit_markdown(markdown: str, path: Path | None) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kernelopt", description="Run and compare KernelOpt inference regression checks"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="list available regression cases")

    for command, help_text in (
        ("baseline", "measure the cases and save a baseline report"),
        ("compare", "measure (or load) a candidate and gate it against a baseline"),
    ):
        sub = subparsers.add_parser(command, help=help_text)
        sub.add_argument("--device", default="cuda", help="torch device (default: cuda)")
        sub.add_argument(
            "--cases",
            nargs="+",
            metavar="CASE",
            help=f"cases to run, or 'all' (default: {' '.join(DEFAULT_CASES)})",
        )
        sub.add_argument("--output", type=Path, help="write the run report as JSON")
        sub.add_argument("--markdown", type=Path, help="write a Markdown summary")
        sub.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
        sub.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
        sub.add_argument("--seed", type=int, default=1234)

    compare_parser = subparsers.choices["compare"]
    compare_parser.add_argument("--baseline", type=Path, required=True)
    compare_parser.add_argument(
        "--current", type=Path, help="compare an existing run report instead of measuring"
    )
    compare_parser.add_argument("--threshold-percent", type=float, default=DEFAULT_THRESHOLD_PERCENT)
    compare_parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    compare_parser.add_argument(
        "--no-significance",
        action="store_true",
        help="fail on any median increase past the threshold, even if within noise",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "list":
            for name, spec in case_registry.REGISTRY.items():
                marker = "*" if name in DEFAULT_CASES else " "
                print(f"{marker} {name:<20} {spec.description}")
            print("\n* = part of the default suite")
            return 0

        if args.command == "compare" and args.current:
            current = _load(args.current)
        else:
            current = run(
                args.device, cases=args.cases, warmup=args.warmup, repeats=args.repeats, seed=args.seed
            )
            _print_run(current)
            _write_json(current, args.output)

        if args.command == "baseline":
            _emit_markdown(render_run_markdown(current), args.markdown)
            return 0 if all(result["correctness"]["passed"] for result in current["results"]) else 1

        comparison = compare(
            _load(args.baseline),
            current,
            args.threshold_percent,
            confidence=args.confidence,
            require_significance=not args.no_significance,
        )
        comparison_path = args.output.with_suffix(".comparison.json") if args.output else None
        _write_json(comparison, comparison_path)
        _print_comparison(comparison)
        _emit_markdown(render_comparison_markdown(comparison), args.markdown)
        return 0 if comparison["passed"] else 1
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
