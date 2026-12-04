"""Experimental full-gradient Gaussian DQN for deterministic dynamics."""

import torch
from torch import nn

from general_q.agents.td3 import mlp


class WassersteinDQN:
    """Tensor-native learner with caller-supplied finite action candidates.

    The network predicts a mean and a signed scale; abs(scale) is the
    standard deviation. Unlike exp(log_std), this can represent a point
    mass at a finite parameter value, without a floor. At zero, abs uses
    PyTorch's zero subgradient.

    The target action maximizes the mean, not a sampled return. Gradients
    flow through the selected successor distribution. Argmax is piecewise
    constant and is not differentiated. Only actual termination masks
    bootstrapping (not time-limit truncation).
    """

    def __init__(
        self, observation_dim, action_dim, *, hidden=(128, 128),
        lr=1e-3, gamma=0.99, device="cpu", optimizer_cls=torch.optim.SGD,
    ):
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        self.gamma = gamma
        self.model = mlp(observation_dim + action_dim, 2, hidden).to(device)
        self.optimizer = optimizer_cls(self.model.parameters(), lr=lr)

    def distribution(self, observation, action):
        mean, scale = self.model(
            torch.cat((observation, action), dim=-1)
        ).unbind(dim=-1)
        return mean, scale.abs()

    def candidates(self, observation, actions):
        """Return (B, K) means and stds for (K, A) or (B, K, A) actions."""
        if observation.ndim != 2:
            raise ValueError("observations must have shape (B, D)")
        if actions.ndim == 2:
            actions = actions.unsqueeze(0).expand(observation.shape[0], -1, -1)
        if (
            actions.ndim != 3 or actions.shape[0] != observation.shape[0]
            or actions.shape[1] == 0
        ):
            raise ValueError("expected nonempty (K, A) or (B, K, A) actions")
        obs = observation.unsqueeze(1).expand(-1, actions.shape[1], -1)
        return self.distribution(obs, actions)

    @torch.no_grad()
    def act(self, observation, actions, *, sample=False):
        """Select candidate indices; sampled returns are optional exploration."""
        mean, std = self.candidates(observation, actions)
        scores = mean + std * torch.randn_like(mean) if sample else mean
        return scores.argmax(dim=-1)

    def loss_terms(self, batch, next_actions):
        """Squared W2 residual, including gradients on both sides."""
        mean, std = self.distribution(batch.observation, batch.action)
        next_mean, next_std = self.candidates(batch.new_observation, next_actions)
        best = next_mean.argmax(dim=-1, keepdim=True)
        next_mean = next_mean.gather(-1, best).squeeze(-1)
        next_std = next_std.gather(-1, best).squeeze(-1)

        terminal = batch.is_terminal.reshape(-1)
        reward = batch.reward.reshape(-1)
        discount = self.gamma * (~terminal).to(mean.dtype)
        target_mean = reward + discount * next_mean
        target_std = discount * next_std
        return (mean - target_mean).square(), (std - target_std).square()

    def loss(self, batch, next_actions):
        mean_loss, std_loss = self.loss_terms(batch, next_actions)
        return (mean_loss + std_loss).mean()

    def update(self, batch, next_actions):
        mean_loss, std_loss = self.loss_terms(batch, next_actions)
        loss = (mean_loss + std_loss).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return {
            "loss": loss.detach(),
            "mean_loss": mean_loss.mean().detach(),
            "std_loss": std_loss.mean().detach(),
        }
