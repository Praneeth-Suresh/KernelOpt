# Changelog

## 0.2.0

### Added
- `kernelopt` console script with `list`, `baseline` and `compare` subcommands.
- Case registry (`kernelopt/cases.py`) covering all seven catalogue kernels. The
  default suite is still RMSNorm + RoPE, and `--cases ... | all` selects others.
- Noise-aware gate: a deterministic bootstrap confidence interval on the median
  change. Verdicts are `incorrect`, `regression`, `within-noise`, `improvement`
  and `unchanged`. `--no-significance` and `--confidence` tune the gate.
- Raw latency samples, stdev, MAD noise and speedup vs the PyTorch reference in
  run reports.
- Markdown reports (`--markdown`), appended automatically to
  `$GITHUB_STEP_SUMMARY` inside GitHub Actions.
- `compare --current` gates two saved reports offline.
- Incompatibility errors name the environment fields that differ.

### Changed
- CUDA timing uses CUDA events per sample instead of host timers.
- Percentiles use linear interpolation.
- The Triton version is part of the environment compatibility key.
- The git revision is suffixed with `-dirty` for uncommitted trees.
- Report schema version is now `2`. Regenerate v1 baselines.
- CI runs ruff and pytest on Python 3.10–3.12 with CPU-only PyTorch, plus a CLI
  smoke test. Lint failures now fail the build.
- The README merges the two concatenated versions into one.
