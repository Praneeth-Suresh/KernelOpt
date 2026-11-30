# KernelOpt

KernelOpt is a small, reproducible **GPU inference regression checker for PyTorch
teams**. It is for an ML infrastructure engineer changing a kernel, PyTorch
version, or compiler setting who needs to know whether latency regressed on the
same NVIDIA GPU and software stack.

The checker runs representative inputs through a PyTorch reference and the
KernelOpt implementation, validates the outputs, measures synchronized
steady-state latency, records environment metadata, and compares the result with
a saved baseline. A correctness failure or a latency increase above the
configured threshold returns a nonzero exit status for CI.

## Quick start

Install the package and development dependencies:

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Run the CPU-verifiable workflow (useful for checking the harness and comparison
logic):

```bash
.venv/bin/python -m kernelopt.regression baseline \
  --device cpu --warmup 5 --repeats 20 --output baseline.json
.venv/bin/python -m kernelopt.regression compare \
  --device cpu --baseline baseline.json --warmup 5 --repeats 20 \
  --threshold-percent 5 --output current.json
```

For an NVIDIA runner, install the CUDA-compatible PyTorch build and optional
Triton dependency (`pip install -e '.[dev,gpu]'`), then replace `--device cpu`
with `--device cuda`. The compare command writes the new run to `current.json`
and its comparison to `current.comparison.json`.

## Supported regression scope

The initial suite intentionally contains two representative transformer
inference operations:

| Case | Input shape | Why it is representative |
| --- | --- | --- |
| RMSNorm | `[128, 1024]` | Batch of hidden-state rows and an affine weight |
| Rotary embedding | `[2, 512, 16, 64]` | Batch, sequence, attention heads, and head dimension |

These are fixed, documented smoke shapes rather than a claim to cover every
model. The implementations are `kernelopt.kernels.rms_norm.rms_norm` and
`kernelopt.kernels.rope.rotary_embedding`; on CUDA they use Triton, while CPU
uses the PyTorch reference fallback. Other kernels in the catalogue are
implemented and tested, but are not yet part of this regression contract.

Each run uses a deterministic seed, warmup iterations, synchronized timing,
repeated samples, and mean/median/p95/min/max latency. Correctness compares the
implementation with the PyTorch reference using dtype-aware tolerances. A
baseline and current run must have the same device identity, CUDA/driver/Torch/
Python metadata, cases, shapes, and dtypes. Git revision is recorded as
evidence but is deliberately not a compatibility key because the code revision
is what the experiment is changing.

## Baselines and CI

Save a baseline on the exact self-hosted GPU/software environment used by CI:

```bash
python -m kernelopt.regression baseline \
  --device cuda --warmup 25 --repeats 100 --output baseline.json
```

Compare a candidate:

```bash
python -m kernelopt.regression compare \
  --device cuda --baseline baseline.json --threshold-percent 5 \
  --warmup 25 --repeats 100 --output candidate.json
```

The command prints a human-readable summary and returns `0` only when every
case is correct and no median latency increase exceeds the threshold. It returns
`1` for a failed correctness or performance gate and `2` for an invalid or
incompatible invocation.

An adaptable self-hosted GPU workflow is in
`.github/workflows/gpu-regression.example.yml`. It expects a baseline artifact
or a checked-in baseline produced on the same runner class; it does not invent a
baseline in CI.

## What is implemented vs planned

Implemented in this repository:

* Python/Torch implementations and CPU reference fallbacks for the kernel
  catalogue in `kernelopt/kernels/`.
* Correctness tests in `tests/test_kernels.py`.
* The RMSNorm/RoPE regression runner in `kernelopt/regression.py`.
* JSON reports, human-readable output, environment compatibility checks, and
  regression exit codes.

The old roadmap and educational documents describe possible future work. The
large `basics/`, recipes, autotuning, Nsight analysis, and end-to-end model
benchmark trees described there are not a complete implemented product in this
checkout. In particular, isolated kernel measurements are not evidence of a
full-model latency improvement; KernelOpt does not currently measure a complete
model.

## Evidence and limitations

Run the CPU test suite:

```bash
python -m pytest
```

GPU validation requires an NVIDIA GPU, a CUDA-enabled PyTorch installation, and
Triton. CPU tests validate reference behavior, report generation, comparison
logic, and failure handling, but cannot prove CUDA kernel performance. Results
are sensitive to GPU clocks, load, driver, PyTorch, Triton, and compiler
settings, which is why baselines must come from the same environment. The
current suite reports operation latency only; it does not claim end-to-end
model speedups, multi-GPU behavior, or performance portability to AMD/Intel.

Validation performed for this workflow:

```text
/usr/bin/python3.12 -m pytest -q
13 passed
/usr/bin/python3.12 -m kernelopt.regression baseline --device cpu --warmup 1 --repeats 2 --output /tmp/kernelopt-baseline.json
completed; RMSNorm and RoPE correctness PASS
/usr/bin/python3.12 -m kernelopt.regression compare --device cpu --baseline /tmp/kernelopt-baseline.json --warmup 1 --repeats 2 --threshold-percent 5 --output /tmp/kernelopt-current.json
exit 1; the intentionally fresh CPU run exceeded 5% for both cases
```

The installed Torch runtime reported `cuda_available=False`, so no GPU example
was run and no GPU speedup is claimed. The CPU timing result above is only a
harness smoke test; use a stable, same-hardware GPU baseline for performance
decisions.

## License

MIT. See [LICENSE](LICENSE).
# KernelOpt

Learn how to map simple tensor operations onto a GPU, starting with [vector addition](basics/vector_add/README.md). The worked example compares scalar and vectorized CUDA kernels, explains coalescing and tail handling, and includes reference tests and a benchmark driver.

## Start with vector addition

1. Read the [worked example](basics/vector_add/README.md) and the [short explanation of the memory mapping](docs/vector-add.md).
2. On Python 3.10 or newer, run the reference checks. A GPU is not required:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -e '.[dev]'
   python -m pytest tests/
   ```

3. On a CUDA-capable NVIDIA GPU with the matching toolkit, NVCC and CMake, follow the [vector-add benchmarking and profiling instructions](basics/vector_add/README.md#measure-on-your-gpu). The CPU checks are correctness checks, not GPU timing results.

## What is implemented

| Area | Where to start |
| --- | --- |
| Worked CUDA example | [Vector addition](basics/vector_add/) includes the kernel, build files, reference tests and profiling driver. |
| Python examples | [Kernel implementations](kernelopt/kernels/) include vector-add, row softmax, RMS norm, fused bias + GELU, depthwise convolution, diffusion timestep embedding and rotary embedding. Consult each implementation for its device-specific path. |
| GPU measurements | [Benchmark harness](kernelopt/benchmark.py) reports median and p95 latency. The [checked-in catalogue](results/catalogue.jsonl) records that the initial run had no CUDA device; it contains no measured speedup. |
| Next steps | [Roadmap](ROADMAP.md) and [historical project status](PROJECT_STATUS.md) distinguish completed work from proposed foundations, recipes and case studies. |

## Contributing

Include a reference operation, correctness checks on awkward as well as aligned shapes, and the raw benchmark output for any performance claim. Record the GPU, driver, CUDA version, input size and dtype, and git revision so the number can be reproduced. See [contributor guidelines](CONTRIBUTING.md), [optimization principles](docs/optimization-principles.md), and [references](docs/REFERENCES.md).

[MIT license](LICENSE).
