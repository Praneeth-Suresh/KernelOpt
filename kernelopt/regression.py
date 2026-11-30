"""GPU inference regression checks for the implemented KernelOpt kernels."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from .kernels.rms_norm import rms_norm, rms_norm_reference
from .kernels.rope import rotary_embedding, rotary_embedding_reference

DEFAULT_CASES = ("rms_norm", "rotary_embedding")
DEFAULT_WARMUP = 25
DEFAULT_REPEATS = 100


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple[int, ...]
    args: tuple[torch.Tensor, ...]
    reference: Callable[[], torch.Tensor]
    implementation: Callable[[], torch.Tensor]


@dataclass
class Statistics:
    mean_us: float
    median_us: float
    p95_us: float
    min_us: float
    max_us: float


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time(fn: Callable[[], torch.Tensor], device: torch.device, warmup: int, repeats: int) -> Statistics:
    for _ in range(warmup):
        fn()
    _synchronize(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _synchronize(device)
        samples.append((time.perf_counter() - start) * 1_000_000)
    ordered = sorted(samples)
    percentile = lambda fraction: ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]
    return Statistics(
        mean_us=sum(samples) / len(samples),
        median_us=percentile(0.5),
        p95_us=percentile(0.95),
        min_us=ordered[0],
        max_us=ordered[-1],
    )


def _make_cases(device: torch.device, seed: int) -> list[Case]:
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    rms_x = torch.randn((128, 1024), device=device, dtype=dtype, generator=generator)
    rms_weight = torch.randn((1024,), device=device, dtype=dtype, generator=generator)
    rms_reference = lambda: rms_norm_reference(rms_x, rms_weight)
    rms_implementation = lambda: rms_norm(rms_x, rms_weight)

    rope_x = torch.randn((2, 512, 16, 64), device=device, dtype=dtype, generator=generator)
    phases = torch.randn((512, 32), device=device, dtype=torch.float32, generator=generator)
    rope_cos, rope_sin = phases.cos().to(dtype), phases.sin().to(dtype)
    rope_reference = lambda: rotary_embedding_reference(rope_x, rope_cos, rope_sin)
    rope_implementation = lambda: rotary_embedding(rope_x, rope_cos, rope_sin)

    return [
        Case("rms_norm", tuple(rms_x.shape), (rms_x, rms_weight), rms_reference, rms_implementation),
        Case(
            "rotary_embedding",
            tuple(rope_x.shape),
            (rope_x, rope_cos, rope_sin),
            rope_reference,
            rope_implementation,
        ),
    ]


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
        "python": platform.python_version(),
    }


def _git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def _environment_key(environment: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in environment.items() if key != "device"}


def _correctness(case: Case, device: torch.device) -> dict[str, object]:
    with torch.no_grad():
        expected = case.reference()
        actual = case.implementation()
    if device.type == "cuda":
        _synchronize(device)
    difference = (actual.float() - expected.float()).abs()
    reference_scale = expected.float().abs()
    relative = difference / reference_scale.clamp_min(1e-8)
    max_abs = float(difference.max().item())
    max_relative = float(relative.max().item())
    tolerance = 5e-2 if actual.dtype in (torch.float16, torch.bfloat16) else 1e-5
    return {
        "passed": bool(torch.allclose(actual, expected, rtol=tolerance, atol=tolerance)),
        "max_abs_error": max_abs,
        "max_relative_error": max_relative,
        "rtol": tolerance,
        "atol": tolerance,
    }


def run(
    device_name: str,
    cases: tuple[str, ...] = DEFAULT_CASES,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    seed: int = 1234,
) -> dict[str, object]:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    device = torch.device(device_name)
    available = {case.name: case for case in _make_cases(device, seed)}
    unknown = set(cases) - set(available)
    if unknown:
        raise ValueError(f"unknown regression case(s): {', '.join(sorted(unknown))}")
    results = []
    for name in cases:
        case = available[name]
        with torch.no_grad():
            correctness = _correctness(case, device)
            reference_stats = _time(case.reference, device, warmup, repeats)
            implementation_stats = _time(case.implementation, device, warmup, repeats)
        results.append(
            {
                "name": case.name,
                "shape": list(case.shape),
                "dtype": str(case.args[0].dtype),
                "correctness": correctness,
                "reference": asdict(reference_stats),
                "implementation": asdict(implementation_stats),
            }
        )
    return {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "environment": _environment(device),
        "configuration": {"cases": list(cases), "warmup": warmup, "repeats": repeats, "seed": seed},
        "results": results,
    }


def compare(baseline: dict[str, object], current: dict[str, object], threshold_percent: float) -> dict[str, object]:
    if baseline.get("schema_version") != current.get("schema_version"):
        raise ValueError("baseline and current report schemas are incompatible")
    if _environment_key(baseline["environment"]) != _environment_key(current["environment"]):
        raise ValueError("baseline and current environments are incompatible")
    if baseline["configuration"] != current["configuration"]:
        raise ValueError("baseline and current benchmark configurations are incompatible")
    baseline_results = {result["name"]: result for result in baseline["results"]}
    current_results = {result["name"]: result for result in current["results"]}
    if set(baseline_results) != set(current_results):
        raise ValueError("baseline and current case sets are incompatible")
    comparisons = []
    passed = True
    for name, result in current_results.items():
        old = baseline_results[name]
        if old["shape"] != result["shape"] or old["dtype"] != result["dtype"]:
            raise ValueError(f"baseline and current inputs differ for {name}")
        correctness_passed = result["correctness"]["passed"]
        old_latency = old["implementation"]["median_us"]
        new_latency = result["implementation"]["median_us"]
        change = (new_latency - old_latency) / old_latency * 100
        regression_passed = change <= threshold_percent
        passed = passed and correctness_passed and regression_passed
        comparisons.append(
            {
                "name": name,
                "baseline_median_us": old_latency,
                "current_median_us": new_latency,
                "percent_change": change,
                "threshold_percent": threshold_percent,
                "correctness": result["correctness"],
                "passed": correctness_passed and regression_passed,
            }
        )
    return {"passed": passed, "threshold_percent": threshold_percent, "results": comparisons}


def _write_report(report: dict[str, object], path: Path | None) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _print_run(report: dict[str, object]) -> None:
    print(f"Environment: {report['environment']}")
    for result in report["results"]:
        stats = result["implementation"]
        print(
            f"{result['name']} {result['shape']} | "
            f"kernel median {stats['median_us']:.2f} us, p95 {stats['p95_us']:.2f} us | "
            f"correctness={'PASS' if result['correctness']['passed'] else 'FAIL'}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and compare KernelOpt inference regression checks")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("baseline", "compare"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--device", default="cuda")
        subparser.add_argument("--output", type=Path)
        subparser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
        subparser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
        subparser.add_argument("--seed", type=int, default=1234)
    compare_parser = subparsers.choices["compare"]
    compare_parser.add_argument("--baseline", type=Path, required=True)
    compare_parser.add_argument("--threshold-percent", type=float, default=5.0)
    args = parser.parse_args(argv)
    try:
        current = run(args.device, warmup=args.warmup, repeats=args.repeats, seed=args.seed)
        _print_run(current)
        _write_report(current, args.output)
        if args.command == "compare":
            comparison = compare(
                json.loads(args.baseline.read_text(encoding="utf-8")),
                current,
                args.threshold_percent,
            )
            _write_report(comparison, args.output.with_suffix(".comparison.json") if args.output else None)
            for result in comparison["results"]:
                print(
                    f"{result['name']}: {result['percent_change']:+.2f}% "
                    f"(threshold {args.threshold_percent:.2f}%) -> "
                    f"{'PASS' if result['passed'] else 'FAIL'}"
                )
            return 0 if comparison["passed"] else 1
        return 0 if all(result["correctness"]["passed"] for result in current["results"]) else 1
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
