"""Dense and residual networks with static architecture and array-only weights."""

from collections.abc import Sequence
from math import isqrt
from typing import Literal, NamedTuple, get_args, overload

import jax
import jax.numpy as jnp

type Architecture = Literal["tanh", "silu", "resnet", "pre-ln-resnet", "affine-resnet", "cnn"]
type Initializer = Literal["native", "legacy"]

ARCHITECTURES = get_args(Architecture.__value__)
INITIALIZERS = get_args(Initializer.__value__)
RESIDUAL = ("resnet", "pre-ln-resnet", "affine-resnet")


class Weights(NamedTuple):
    affine: tuple[tuple[jax.Array, jax.Array], ...]
    norm: tuple[tuple[jax.Array, jax.Array], ...]


def init(
    key: jax.Array,
    sizes: Sequence[int],
    architecture: str,
    initializer: str,
    *,
    context_dim: int = 0,
) -> Weights:
    if architecture == "cnn":
        side = isqrt(sizes[0])
        if side < 8 or side * side != sizes[0]:
            raise ValueError("cnn requires flattened square grayscale observations")
        *conv_keys, dense_key = jax.random.split(key, 4)
        channels = (1, 16, 32, 64)
        conv = []
        for k, source, target in zip(conv_keys, channels[:-1], channels[1:]):
            limit = (6 if initializer == "native" else 1)**0.5 / (9 * source)**0.5
            w = jax.random.uniform(
                k, (3, 3, source, target), minval=-limit, maxval=limit
            )
            conv.append((w, jnp.zeros(target, jnp.float32)))
            side = (side + 1) // 2
        dense = init(dense_key, (side * side * channels[-1] + context_dim, *sizes[1:]), "silu", initializer)
        return Weights((*conv, *dense.affine), dense.norm)
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, source, target) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        # Preserve the legacy head scale for small initial logits, values and regrets.
        gain = (
            6.0**0.5
            if architecture != "tanh" and initializer == "native" and i < len(keys) - 1
            else 1.0
        )
        limit = gain * source**-0.5
        weights = jax.random.uniform(k, (source, target), minval=-limit, maxval=limit)
        layers.append((weights, jnp.zeros(target, jnp.float32)))
    norm = ()
    if architecture in ("pre-ln-resnet", "affine-resnet"):
        norm = tuple(
            (jnp.ones(width, jnp.float32), jnp.zeros(width, jnp.float32))
            for width in sizes[2:-1]
        )
    return Weights(tuple(layers), norm)


class LayerActivations(NamedTuple):
    """The layer output includes any residual addition."""

    preactivation: jax.Array
    activation: jax.Array
    output: jax.Array


class ForwardTrace(NamedTuple):
    output: jax.Array
    layers: tuple[LayerActivations, ...]


@overload
def forward(
    weights: Weights,
    x: jax.Array | None,
    architecture: str,
    *,
    first_affine: jax.Array | None = None,
    context: jax.Array | None = None,
    record: Literal[False] = False,
) -> jax.Array: ...


@overload
def forward(
    weights: Weights,
    x: jax.Array | None,
    architecture: str,
    *,
    first_affine: jax.Array | None = None,
    context: jax.Array | None = None,
    record: Literal[True],
) -> ForwardTrace: ...


def forward(
    weights: Weights,
    x: jax.Array | None,
    architecture: str,
    *,
    first_affine: jax.Array | None = None,
    context: jax.Array | None = None,
    record: bool = False,
) -> jax.Array | ForwardTrace:
    """Optionally return preactivations, activations, and residual states."""
    if architecture == "cnn":
        if x is None or first_affine is not None:
            raise ValueError("cnn requires observations rather than precomputed affine inputs")
        leading = x.shape[:-1]
        side = isqrt(x.shape[-1])
        x = x.reshape((-1, side, side, 1))
        layers = []
        for w, bias in weights.affine[:3]:
            pre = jax.lax.conv_general_dilated(
                x, w, (2, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
            ) + bias
            x = jax.nn.silu(pre)
            if record:
                shape = (*leading, *x.shape[1:])
                layers.append(LayerActivations(pre.reshape(shape), x.reshape(shape), x.reshape(shape)))
        x = x.reshape((*leading, -1))
        if context is not None:
            # Latent inputs enter after the convolutional encoder. Extra
            # leading latent-sample axes reuse the same encoded observation.
            if record:
                raise ValueError("context is unsupported with activation tracing")
            x = jnp.broadcast_to(x, (*context.shape[:-1], x.shape[-1]))
            x = jnp.concatenate((x, context), axis=-1)
        dense = forward(Weights(weights.affine[3:], weights.norm), x, "silu", record=record)
        if record:
            assert isinstance(dense, ForwardTrace)
            return ForwardTrace(dense.output, (*layers, *dense.layers))
        return dense
    if context is not None:
        raise ValueError("context is only supported by the CNN; concatenate MLP inputs")
    if first_affine is None:
        assert x is not None
        w, bias = weights.affine[0]
        first_affine = x @ w + bias
    if len(weights.affine) == 1:
        return ForwardTrace(first_affine, ()) if record else first_affine
    activate = jnp.tanh if architecture == "tanh" else jax.nn.silu
    x = activate(first_affine)
    activations = [LayerActivations(first_affine, x, x)] if record else None
    for i, (w, bias) in enumerate(weights.affine[1:-1]):
        branch_input = x
        if weights.norm:
            if architecture == "pre-ln-resnet":
                centered = x - x.mean(-1, keepdims=True)
                branch_input = centered * jax.lax.rsqrt(
                    (centered**2).mean(-1, keepdims=True) + 1e-5
                )
            gain, shift = weights.norm[i]
            branch_input = branch_input * gain + shift
        pre = branch_input @ w + bias
        activated = activate(pre)
        # One affine transform per residual branch keeps depth and weights matched to the MLP.
        x = (
            x + activated * (len(weights.affine) - 2) ** -0.5
            if architecture in RESIDUAL
            else activated
        )
        if activations is not None:
            activations.append(LayerActivations(pre, activated, x))
    w, bias = weights.affine[-1]
    output = x @ w + bias
    return (
        ForwardTrace(output, tuple(activations)) if activations is not None else output
    )
