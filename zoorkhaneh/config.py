"""Typed configuration shared by the trainer and its research commands."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import tyro

from . import latent, networks, rmrl, simplex

type Device = Literal["cpu", "gpu"]
CLI_MARKERS = (tyro.conf.FlagCreatePairsOff, tyro.conf.DisallowNone)


def parse_config[T](schema: type[T], argv: Sequence[str] | None = None) -> T:
    return tyro.cli(schema, args=argv, config=CLI_MARKERS)


@dataclass(frozen=True, kw_only=True)
class NetworkConfig:
    # Hidden network shared by the actor and critic heads.
    architecture: networks.Architecture = rmrl.Model.architecture
    hidden: tuple[int, ...] = rmrl.Model.hidden
    # Legacy initialization reuses the tanh baseline's affine initializer.
    initializer: networks.Initializer = rmrl.Model.initializer
    # Continuous regret embedding width.
    feature_dim: int = rmrl.Model.feature_dim

    def __post_init__(self) -> None:
        if not self.hidden or min(self.feature_dim, *self.hidden) < 1:
            raise ValueError("network widths must be positive")

    def model(
        self,
        obs_dim: int,
        action_dim: int,
        discrete: bool,
        *,
        bins: int = rmrl.Model.bins,
        critic: rmrl.Critic = rmrl.Model.critic,
        policy: simplex.Policy = rmrl.Model.policy,
        hypotheses: int = rmrl.Model.hypotheses,
        latent_loss: latent.Loss = rmrl.Model.latent_loss,
        evidence_beta: float = rmrl.Model.evidence_beta,
    ) -> rmrl.Model:
        return rmrl.Model(
            obs_dim,
            action_dim,
            discrete,
            hidden=self.hidden,
            bins=bins,
            critic=critic,
            architecture=self.architecture,
            initializer=self.initializer,
            feature_dim=self.feature_dim,
            policy=policy,
            hypotheses=hypotheses,
            latent_loss=latent_loss,
            evidence_beta=evidence_beta,
        )


@dataclass(frozen=True, kw_only=True)
class TrainConfig(NetworkConfig):
    """Asynchronous CPU collection and device-resident RMRL learning."""

    env: str = "CartPole-v1"
    envs: int = 8
    device: Device = "gpu"
    steps: int = 1_000_000
    # Exact update budget on frozen replay.
    offline_updates: int | None = None
    capacity: int = 1_000_000
    # Experimental in-place JAX Ref replay; compare against donated arrays.
    mutable_replay: bool = False
    # Preload a transition archive. Repeat to combine files.
    load_replay: tyro.conf.UseAppendAction[tuple[str, ...]] = ()
    # Save the final replay as an NPZ archive.
    save_replay: str | None = None
    batch_size: int = 128
    warmup: int = 1024
    gamma: float = 0.99
    lr: float = 0.003
    optimizer: Literal["adam", "sgd"] = "adam"
    mode: rmrl.LossMode = "double"
    # Power of the regret inside the single or single-exact policy expectation.
    regret_gap: rmrl.RegretGap = "squared"
    # Direct Q, latent Q (both discrete only), or anchored V-D critic.
    critic: rmrl.Critic = rmrl.Model.critic
    # Number of discrete latent worlds sharing an observation encoder.
    hypotheses: int = rmrl.Model.hypotheses
    # Joint minibatch evidence or uniform expected squared residual.
    latent_loss: latent.Loss = rmrl.Model.latent_loss
    # Inverse squared reward scale of the Gaussian evidence factor.
    evidence_beta: float = rmrl.Model.evidence_beta
    # Stop the gradient through the successor value only.
    detach_value: bool = False
    policy: simplex.Policy = rmrl.Model.policy
    policy_bins: int = rmrl.Model.bins
    epsilon: float = 0.1
    seed: int = 0
    collect_chunk: int = 32
    update_chunk: int = 128
    publish_seconds: float = 1.0
    # Optional atomically replaced actor-only snapshot for an independent viewer.
    actor_path: str | None = None
    log_seconds: float = 2.0
    # Evaluation interval in environment steps (online) or updates (offline).
    eval_every: int = 5000
    eval_episodes: int = 10
    wandb: bool = False
    wandb_project: str = "zoorkhaneh"
    wandb_name: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        latent.validate(self.hypotheses, self.latent_loss, self.evidence_beta)
        if (
            min(
                self.envs,
                self.steps,
                self.capacity,
                self.batch_size,
                self.collect_chunk,
                self.update_chunk,
            )
            < 1
            or self.capacity % self.envs
            or self.capacity // self.envs < 3
            or 2**31 <= self.capacity
            or self.warmup < 0
            or self.policy_bins < 2
            or self.eval_every < 0
            or self.eval_episodes < 0
            or not 0 <= self.gamma <= 1
            or not 0 <= self.epsilon <= 1
            or not all(
                isfinite(x) and 0 < x
                for x in (self.lr, self.publish_seconds, self.log_seconds)
            )
        ):
            raise ValueError("invalid configuration")
        if self.offline_updates is not None and self.actor_path is not None:
            raise ValueError("--actor-path currently requires online collection")
        if self.offline_updates is not None and (
            self.offline_updates < 1 or not self.load_replay
        ):
            raise ValueError(
                "--offline-updates requires a positive budget and --load-replay"
            )
