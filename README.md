# KernelOpt

[![CI](https://github.com/Praneeth-Suresh/KernelOpt/actions/workflows/ci.yml/badge.svg)](https://github.com/Praneeth-Suresh/KernelOpt/actions/workflows/ci.yml)

KernelOpt is a small, reproducible **GPU inference latency regression checker for
PyTorch teams**. It is for an ML infrastructure engineer who changes a kernel, a
PyTorch/Triton version, or a compiler setting and needs to know, in CI, whether
latency regressed on the same NVIDIA GPU and software stack.

For each case it:

1. builds deterministic, representative inference inputs;
2. checks the KernelOpt implementation against a PyTorch reference with
   dtype-aware tolerances;
3. measures steady-state latency (CUDA events on GPU), keeping the raw samples;
4. records the environment (GPU, driver, CUDA, Torch, Triton, Python, git revision);
5. compares with a saved baseline using a **noise-aware gate**: a case only fails
   when its median slowed past the threshold *and* a bootstrap confidence interval
   says the slowdown is real.

The result is a terminal summary, JSON reports, a Markdown table (posted to the
GitHub Actions job summary automatically), and an exit code for CI.

```text
## KernelOpt regression check: ❌ FAIL

|    | Case               | Baseline (µs) | Current (µs) | Change   | CI               | Verdict      |
| 🔺 | `rms_norm`         |  8.41         |  9.62        | +14.39%  | [+11.2%, +17.0%] | regression   |
| 〰️ | `rotary_embedding` | 21.30         | 22.71        |  +6.62%  | [-1.9%, +12.4%]  | within-noise |
| 🚀 | `row_softmax`      | 40.12         | 31.05        | -22.61%  | [-24.0%, -20.9%] | improvement  |
```

<sub>Illustrative output only. Numbers are not measurements, see [Evidence](#evidence-and-limitations).</sub>

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'          # add ,gpu for Triton on an NVIDIA machine
kernelopt list                   # show available regression cases
```

Check the harness on CPU. This exercises correctness and comparison logic but does
not measure GPU kernels:

```bash
kernelopt baseline --device cpu --warmup 5 --repeats 30 --output baseline.json
kernelopt compare  --device cpu --warmup 5 --repeats 30 --baseline baseline.json \
                   --output current.json --markdown current.md
```

On an NVIDIA machine (`pip install -e '.[dev,gpu]'`), use `--device cuda` (the
default) and the default `--warmup 25 --repeats 100`.

`python -m kernelopt.regression ...` works in place of the `kernelopt` script.

## Regression cases

| Case | Input | Default suite |
| --- | --- | :---: |
| `rms_norm` | `[128, 1024]` hidden-state rows + affine weight | ✔ |
| `rotary_embedding` | `[batch 2, seq 512, heads 16, head_dim 64]` | ✔ |
| `vector_add` | two 1M-element vectors | |
| `row_softmax` | `[4096, 1024]` attention-score rows | |
| `fused_bias_gelu` | `[512, 4096]` MLP activation + bias | |
| `cnn_depthwise` | NHWC `[8, 56, 56, 64]`, 3×3 depthwise + ReLU | |
| `diffusion_embedding` | 256 timesteps × 320-dim sinusoidal embedding | |

Select cases with `--cases rms_norm row_softmax` or `--cases all`. Inputs are
seeded per case, so selecting a subset never changes another case's tensors. GPU
runs use `float16` (`diffusion_embedding` produces `float32`), and CPU runs use
`float32`. On CUDA the implementations are Triton kernels. On CPU they fall back to
the PyTorch reference.

These are fixed smoke shapes, not a claim to cover every model.

## How the gate decides

For each case, `compare` computes the percent change in median latency and a
deterministic bootstrap confidence interval (95% by default) for that change from
the raw samples of both runs:

| Verdict | Condition | Fails CI |
| --- | --- | :---: |
| `incorrect` | output differs from the reference beyond tolerance, or is non-finite | ✔ |
| `regression` | change > threshold **and** CI lower bound > 0 | ✔ |
| `within-noise` | change > threshold but the CI includes 0 | |
| `improvement` | change < −threshold and CI upper bound < 0 | |
| `unchanged` | otherwise | |

Use `--no-significance` to fail on any median increase past the threshold, and
`--confidence 0.99` for a stricter interval. Each run also reports a robust noise
estimate (median absolute deviation as a percentage of the median). If the noise
is close to your threshold, raise `--repeats`, lock GPU clocks, or isolate the
runner before trusting the gate.

A baseline and candidate must match on schema version, device identity, CUDA,
driver, Torch, Triton and Python versions, and on cases, shapes, dtypes, warmup,
repeats and seed. Otherwise `compare` exits `2` and names the field that differs.
The git revision is recorded but deliberately not a compatibility key, because the
code is what the experiment changes.

**Exit codes:** `0` pass · `1` correctness or latency gate failed · `2` invalid
invocation or incompatible reports.

### Comparing saved runs

`--current candidate.json` compares two existing reports without measuring
anything. This is useful for re-gating archived CI artifacts or trying out
thresholds:

```bash
kernelopt compare --baseline baseline.json --current candidate.json --threshold-percent 3
```

## CI

* [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, unit tests
  and a CPU CLI smoke test on Python 3.10–3.12.
* [`.github/workflows/gpu-regression.example.yml`](.github/workflows/gpu-regression.example.yml)
  is an adaptable self-hosted GPU job. It optionally locks clocks, runs the gate,
  posts the Markdown table to the job summary, and uploads the reports. It expects
  a baseline produced on the same runner class. It never invents one.

## Learning material

The repository started as explanation-first kernel material, and that material
is still here:

* [Vector addition worked example](basics/vector_add/README.md): scalar vs
  vectorized CUDA kernels, coalescing, tail handling, reference tests and a
  profiling driver ([memory-mapping notes](docs/vector-add.md)).
* Per-kernel notes in [`docs/`](docs/), including
  [optimization principles](docs/optimization-principles.md) and
  [references](docs/REFERENCES.md).
* Triton implementations in [`kernelopt/kernels/`](kernelopt/kernels/).

[`ROADMAP.md`](ROADMAP.md) and [`PROJECT_STATUS.md`](PROJECT_STATUS.md) are
historical planning documents. The recipe, autotuning, Nsight-analysis and
end-to-end model trees they describe are **not** implemented in this checkout.

## Evidence and limitations

* CPU tests validate reference behaviour, report generation, the statistics, the
  comparison logic and failure handling. They cannot show CUDA kernel performance.
* No GPU measurement has been checked into this repository, and no GPU speedup is
  claimed. [`results/catalogue.jsonl`](results/catalogue.jsonl) records that the
  initial run had no CUDA device.
* Results depend on GPU clocks, load, driver, PyTorch, Triton and compiler
  settings, which is why baselines must come from the same environment.
* The suite measures isolated operation latency only. It does not measure
  end-to-end model latency, multi-GPU behaviour, or portability to AMD/Intel GPUs.

## Contributing

To add a regression case, register a builder in
[`kernelopt/cases.py`](kernelopt/cases.py) that returns the reference and
implementation callables. The registry test then checks it automatically. Any
performance claim must include raw benchmark output with the GPU, driver, CUDA
version, input size, dtype and git revision. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
