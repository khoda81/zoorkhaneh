"""Tensor-native, one-step TD3 for flat continuous observations/actions.

Collection, exploration, environment action scaling, replay ownership and
logging are caller responsibilities. The critic sees normalized actions.
"""

from copy import deepcopy
from math import isfinite
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class TransitionBatch(NamedTuple):
    observation: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    is_terminal: torch.Tensor
    new_observation: torch.Tensor

    @classmethod
    def from_replay(cls, sample):
        return cls(*(sample.map[field].data for field in cls._fields))


def mlp(input_dim, output_dim, hidden):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class TD3:
    """One gradient update per call; no environment or replay dependency.

    Observations and actions are float32 tensors of shape (batch, features).
    Rewards and terminal flags are (batch,) or (batch, 1). Terminal flags
    are bool; truncations bootstrap. Actions, including replay actions,
    are in [-1, 1], not the environment's physical action units.
    """

    def __init__(
        self, observation_dim, action_dim, *, hidden=(400, 300),
        lr=1e-3, gamma=0.99, tau=0.005, policy_delay=2,
        target_noise=0.2, target_noise_clip=0.5,
        device="cpu", fused=None,
    ):
        if min(observation_dim, action_dim, *hidden) <= 0 or policy_delay < 1:
            raise ValueError("Invalid network dimensions or policy delay")
        if not all(isfinite(x) for x in (lr, gamma, tau, target_noise, target_noise_clip)):
            raise ValueError("Hyperparameters must be finite")
        if lr <= 0 or not 0 <= gamma <= 1 or not 0 <= tau <= 1:
            raise ValueError("Invalid learning rate, discount or target update rate")
        if target_noise < 0 or target_noise_clip < 0:
            raise ValueError("Target noise and clipping must be nonnegative")
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.target_noise = target_noise
        self.target_noise_clip = target_noise_clip

        self.actor = nn.Sequential(
            *mlp(observation_dim, action_dim, hidden), nn.Tanh(),
        ).to(device=device, dtype=torch.float32)
        self.critics = nn.ModuleList([
            mlp(observation_dim + action_dim, 1, hidden) for _ in range(2)
        ]).to(device=device, dtype=torch.float32)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critics_target = deepcopy(self.critics).requires_grad_(False)
        self.device = next(self.actor.parameters()).device
        if fused is None:
            fused = self.device.type == "cuda"
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=lr, fused=fused,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=lr, fused=fused,
        )
        self.updates = 0

    @torch.no_grad()
    def act(self, observation):
        """Return normalized actions, on the same device as the input."""
        return self.actor(observation)

    def _check_batch(self, batch):
        n = batch.observation.shape[0]
        if n == 0:
            raise ValueError("Empty minibatch")
        for value, shape in (
            (batch.observation, (n, self.observation_dim)),
            (batch.new_observation, (n, self.observation_dim)),
            (batch.action, (n, self.action_dim)),
        ):
            if value.shape != shape:
                raise ValueError("Invalid minibatch feature shape")
        for value in (batch.reward, batch.is_terminal):
            if value.shape not in ((n,), (n, 1)):
                raise ValueError("Invalid scalar minibatch field shape")
        for field, value in zip(batch._fields, batch):
            dtype = torch.bool if field == "is_terminal" else torch.float32
            if value.device != self.device or value.dtype != dtype:
                raise ValueError(f"{field} must have dtype {dtype} on {self.device}")

    @torch.no_grad()
    def _update_targets(self):
        for source, target in (
            (self.actor, self.actor_target),
            (self.critics, self.critics_target),
        ):
            torch._foreach_lerp_(list(target.parameters()), list(source.parameters()), self.tau)

    def update(self, batch, *, noise=None):
        """Apply one TD3 update; return detached device-resident loss tensors.

        Optional noise is already scaled by target_noise, before clipping.
        Supplying it permits deterministic comparisons to other implementations.
        """
        self._check_batch(batch)
        obs, actions, rewards, terminal, next_obs = batch
        rewards = rewards.reshape(-1, 1)
        terminal = terminal.reshape(-1, 1)
        if noise is not None and (
            noise.shape != actions.shape or noise.device != self.device
            or noise.dtype != actions.dtype
        ):
            raise ValueError("Target noise must match the action tensor")

        with torch.no_grad():
            if noise is None:
                noise = torch.randn_like(actions) * self.target_noise
            noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
            next_actions = (self.actor_target(next_obs) + noise).clamp(-1, 1)
            next_input = torch.cat((next_obs, next_actions), dim=-1)
            next_q = torch.minimum(*(q(next_input) for q in self.critics_target))
            target = rewards + (~terminal) * self.gamma * next_q

        inputs = torch.cat((obs, actions), dim=-1)
        critic_loss = sum(F.mse_loss(q(inputs), target) for q in self.critics)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.updates += 1
        metrics = {"critic_loss": critic_loss.detach()}

        if self.updates % self.policy_delay == 0:
            # Backpropagate through Q1 to the actor without computing unused
            # gradients for the critic weights.
            self.critics[0].requires_grad_(False)
            try:
                actor_loss = -self.critics[0](
                    torch.cat((obs, self.actor(obs)), dim=-1)
                ).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
            finally:
                self.critics[0].requires_grad_(True)
            self._update_targets()
            metrics["actor_loss"] = actor_loss.detach()

        return metrics

    def state_dict(self):
        """Training state; construct a matching learner before restoring."""
        return {
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critics_target": self.critics_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state):
        for name in ("actor", "critics", "actor_target", "critics_target"):
            getattr(self, name).load_state_dict(state[name])
        for name in ("actor_optimizer", "critic_optimizer"):
            optimizer = getattr(self, name)
            # Retain this learner's device-appropriate Adam implementation.
            fused = [group["fused"] for group in optimizer.param_groups]
            optimizer.load_state_dict(deepcopy(state[name]))
            for group, use_fused in zip(optimizer.param_groups, fused):
                group["fused"] = use_fused
                group["capturable"] = False
                group["foreach"] = None
                for parameter in group["params"]:
                    step = optimizer.state[parameter].get("step")
                    if step is not None:
                        optimizer.state[parameter]["step"] = step.to(
                            parameter.device if use_fused else "cpu"
                        )
        self.updates = int(state["updates"])
