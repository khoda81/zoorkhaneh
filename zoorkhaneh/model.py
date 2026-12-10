"""Resolve an experiment's Python model definition."""

from dataclasses import dataclass
from importlib import import_module

from .algorithms.discrete import DiscretePolicy


@dataclass(frozen=True)
class ModelSpec:
    module: str
    obs_shape: tuple[int, ...]
    num_actions: int

    def build(self) -> DiscretePolicy:
        policy = import_module(self.module).make_policy(self.obs_shape, self.num_actions)
        if not isinstance(policy, DiscretePolicy) or policy.num_actions != self.num_actions:
            raise ValueError("model module must return a matching DiscretePolicy")
        return policy


def legacy_module(spec: dict) -> str:
    """Only migrate the two known native latent model layouts."""
    if spec.get("critic") != "latent" or spec.get("initializer") != "native" or spec.get("latent_dim") != 1:
        raise ValueError("legacy snapshot requires the latent-q branch or explicit conversion")
    architecture = spec["architecture"]
    hidden = tuple(spec["hidden"])
    if architecture == "silu" and hidden == (64, 64):
        return "zoorkhaneh.models.mlp"
    if architecture == "cnn" and hidden == (256, 256):
        return "zoorkhaneh.models.carracing"
    raise ValueError("legacy model layout has no built-in migration; use latent-q")
