"""Dense and residual networks with static architecture and array-only weights."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

ARCHITECTURES = ("tanh", "silu", "resnet", "pre-ln-resnet", "affine-resnet")
INITIALIZERS = ("native", "legacy")
RESIDUAL = ("resnet", "pre-ln-resnet", "affine-resnet")


class Weights(NamedTuple):
    affine: tuple
    norm: tuple


def init(key, sizes, architecture, initializer):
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


def forward(weights, x, architecture, *, first_affine=None, record=False):
    """Optionally return preactivations, activations, and residual states."""
    activations = [] if record else None
    if first_affine is not None and len(weights.affine) == 1:
        return (first_affine, ()) if record else first_affine
    activate = jnp.tanh if architecture == "tanh" else jax.nn.silu
    for i, (w, bias) in enumerate(weights.affine[:-1]):
        branch_input = x
        if i and weights.norm:
            if architecture == "pre-ln-resnet":
                centered = x - x.mean(-1, keepdims=True)
                branch_input = centered * jax.lax.rsqrt(
                    (centered**2).mean(-1, keepdims=True) + 1e-5
                )
            gain, shift = weights.norm[i - 1]
            branch_input = branch_input * gain + shift
        pre = (
            first_affine
            if i == 0 and first_affine is not None
            else branch_input @ w + bias
        )
        activated = activate(pre)
        # One affine transform per residual branch keeps depth and weights matched to the MLP.
        x = (
            x + activated * (len(weights.affine) - 2) ** -0.5
            if i and architecture in RESIDUAL
            else activated
        )
        if activations is not None:
            activations.append((pre, activated, x))
    w, bias = weights.affine[-1]
    output = x @ w + bias
    return (output, tuple(activations)) if record else output
