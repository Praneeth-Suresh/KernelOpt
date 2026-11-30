"""Registry of regression cases: representative inference inputs per kernel.

Each case builds deterministic inputs on a device and returns a PyTorch
reference callable and the KernelOpt implementation callable over the same
tensors. Shapes are fixed so that baselines stay comparable across runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from .kernels.cnn_depthwise import cnn_depthwise, cnn_depthwise_reference
from .kernels.diffusion_embedding import (
    diffusion_timestep_embedding,
    diffusion_timestep_embedding_reference,
)
from .kernels.fused_bias_gelu import fused_bias_gelu, fused_bias_gelu_reference
from .kernels.rms_norm import rms_norm, rms_norm_reference
from .kernels.rope import rotary_embedding, rotary_embedding_reference
from .kernels.row_softmax import row_softmax, row_softmax_reference
from .kernels.vector_add import vector_add, vector_add_reference

DEFAULT_CASES = ("rms_norm", "rotary_embedding")


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    reference: Callable[[], torch.Tensor]
    implementation: Callable[[], torch.Tensor]
    # Optional (rtol, atol) override; None uses the dtype-aware default.
    tolerance: tuple[float, float] | None = None


@dataclass(frozen=True)
class CaseSpec:
    name: str
    description: str
    build: Callable[[torch.device, torch.dtype, torch.Generator], Case]


def _randn(shape, device, dtype, generator):
    return torch.randn(shape, device=device, dtype=dtype, generator=generator)


def _rms_norm(device, dtype, generator) -> Case:
    x = _randn((128, 1024), device, dtype, generator)
    weight = _randn((1024,), device, dtype, generator)
    return Case(
        "rms_norm",
        tuple(x.shape),
        dtype,
        lambda: rms_norm_reference(x, weight),
        lambda: rms_norm(x, weight),
    )


def _rotary_embedding(device, dtype, generator) -> Case:
    x = _randn((2, 512, 16, 64), device, dtype, generator)
    phases = _randn((512, 32), device, torch.float32, generator)
    cos, sin = phases.cos().to(dtype), phases.sin().to(dtype)
    return Case(
        "rotary_embedding",
        tuple(x.shape),
        dtype,
        lambda: rotary_embedding_reference(x, cos, sin),
        lambda: rotary_embedding(x, cos, sin),
    )


def _vector_add(device, dtype, generator) -> Case:
    a = _randn((1 << 20,), device, dtype, generator)
    b = _randn((1 << 20,), device, dtype, generator)
    return Case(
        "vector_add", tuple(a.shape), dtype, lambda: vector_add_reference(a, b), lambda: vector_add(a, b)
    )


def _row_softmax(device, dtype, generator) -> Case:
    x = _randn((4096, 1024), device, dtype, generator)
    return Case(
        "row_softmax", tuple(x.shape), dtype, lambda: row_softmax_reference(x), lambda: row_softmax(x)
    )


def _fused_bias_gelu(device, dtype, generator) -> Case:
    x = _randn((512, 4096), device, dtype, generator)
    bias = _randn((4096,), device, dtype, generator)
    return Case(
        "fused_bias_gelu",
        tuple(x.shape),
        dtype,
        lambda: fused_bias_gelu_reference(x, bias),
        lambda: fused_bias_gelu(x, bias),
    )


def _cnn_depthwise(device, dtype, generator) -> Case:
    x = _randn((8, 56, 56, 64), device, dtype, generator)
    weight = _randn((64, 3, 3), device, dtype, generator)
    bias = _randn((64,), device, dtype, generator)
    return Case(
        "cnn_depthwise",
        tuple(x.shape),
        dtype,
        lambda: cnn_depthwise_reference(x, weight, bias),
        lambda: cnn_depthwise(x, weight, bias),
    )


def _diffusion_embedding(device, dtype, generator) -> Case:
    timesteps = torch.randint(0, 1000, (256,), device=device, generator=generator)
    dimension = 320
    return Case(
        "diffusion_embedding",
        (256, dimension),
        torch.float32,
        lambda: diffusion_timestep_embedding_reference(timesteps, dimension),
        lambda: diffusion_timestep_embedding(timesteps, dimension),
        # Angles reach ~1000 rad, so float32 argument rounding alone is ~1e-4.
        tolerance=(1e-3, 1e-3),
    )


REGISTRY: dict[str, CaseSpec] = {
    spec.name: spec
    for spec in (
        CaseSpec("rms_norm", "RMSNorm over a [128, 1024] batch of hidden-state rows", _rms_norm),
        CaseSpec(
            "rotary_embedding",
            "RoPE over [batch=2, seq=512, heads=16, head_dim=64]",
            _rotary_embedding,
        ),
        CaseSpec("vector_add", "Elementwise add of two 1M-element vectors", _vector_add),
        CaseSpec("row_softmax", "Softmax over [4096, 1024] attention-score rows", _row_softmax),
        CaseSpec("fused_bias_gelu", "Bias + GELU over a [512, 4096] MLP activation", _fused_bias_gelu),
        CaseSpec("cnn_depthwise", "3x3 depthwise conv + ReLU, NHWC [8, 56, 56, 64]", _cnn_depthwise),
        CaseSpec(
            "diffusion_embedding",
            "Sinusoidal timestep embedding, 256 timesteps x 320 dims",
            _diffusion_embedding,
        ),
    )
}


def resolve(names: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Expand a user selection ("all", names, or None for defaults) into case names."""
    if not names:
        return DEFAULT_CASES
    if "all" in names:
        return tuple(REGISTRY)
    unknown = sorted(set(names) - set(REGISTRY))
    if unknown:
        raise ValueError(
            f"unknown regression case(s): {', '.join(unknown)}; available: {', '.join(REGISTRY)}"
        )
    return tuple(dict.fromkeys(names))


def build(names: tuple[str, ...], device: torch.device, seed: int) -> list[Case]:
    """Build the selected cases. Each case gets its own seeded generator so that
    selecting a subset never changes another case's inputs."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    cases = []
    for index, name in enumerate(REGISTRY):
        if name not in names:
            continue
        generator = torch.Generator(device=device).manual_seed(seed + index)
        cases.append(REGISTRY[name].build(device, dtype, generator))
    order = {name: position for position, name in enumerate(names)}
    return sorted(cases, key=lambda case: order[case.name])
