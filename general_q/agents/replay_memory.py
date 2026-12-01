"""Linked replay with CPU topology and replaceable payload storage."""

import numpy as np
import torch
from gymnasium import Space, spaces

from general_q.agents.replay_index import ReplayIndex
from general_q.agents.replay_storage import TorchReplayStorage


class InvalidMemoryState(Exception):
    pass


class ReplayMemory:
    def __init__(
        self,
        observation_space: Space,
        action_space: Space,
        capacity: int,
        auto_truncate: bool = True,
        device=None,
        *,
        lanes=1,
        seed=None,
        storage_class=TorchReplayStorage,
    ):
        self.observation_space = observation_space
        self.action_space = action_space
        self.auto_truncate = auto_truncate
        self.index = ReplayIndex(capacity, lanes, seed)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        space = spaces.Dict(
            action=action_space,
            reward=spaces.Box(low=-float("inf"), high=float("inf"), shape=()),
            is_terminal=spaces.Box(low=0, high=1, shape=(), dtype=bool),
            new_observation=observation_space,
        )
        self.backend = storage_class(space, self.index.shape, device)

    @property
    def capacity(self):
        return self.index.capacity

    def to(self, device):
        self.backend.to(device)
        return self

    def append_initial(self, new_observation, *, lanes=None):
        scalar = self.index.lanes == 1 and lanes is None
        lanes = self.index.lane_indices(lanes)
        if not len(lanes):
            return
        if not self.auto_truncate and np.any(self.index.open[lanes]):
            raise InvalidMemoryState("Reset of an open trajectory with auto_truncate=False")
        rows = self.index.next_rows(lanes)
        # Initial records have no incoming action or reward and are never
        # sampled as destinations.
        self.backend.write((int(rows[0]), 0) if scalar else np.stack((rows, lanes)), {
            "new_observation": new_observation,
        })
        self.index._advance(lanes, rows, initial=True, closed=False)

    def append_transition(
        self, action, reward, is_terminal, truncated, new_observation, *, lanes=None
    ):
        scalar = self.index.lanes == 1 and lanes is None
        lanes = self.index.lane_indices(lanes)
        if not len(lanes):
            return
        if not np.all(self.index.open[lanes]):
            raise InvalidMemoryState("Transition requires an initial or nonterminal predecessor")
        terminal = np.broadcast_to(np.asarray(is_terminal, dtype=bool), lanes.shape)
        cutoff = np.broadcast_to(np.asarray(truncated, dtype=bool), lanes.shape)
        rows = self.index.next_rows(lanes)
        self.backend.write((int(rows[0]), 0) if scalar else np.stack((rows, lanes)), {
            "action": action,
            "reward": reward,
            "is_terminal": bool(terminal[0]) if scalar else terminal.copy(),
            "new_observation": new_observation,
        })
        self.index._advance(lanes, rows, initial=False, closed=terminal | cutoff)

    def append_step(
        self, action, reward, is_terminal, truncated, new_observation,
        *, reset_observations=None,
    ):
        """Record one vector step and optionally its immediate auto-resets.

        new_observation contains the actual post-action observations,
        including final observations. reset_observations, if provided,
        contains only the closed lanes' reset observations in lane order.
        """
        lanes = self.index.lane_indices()
        closed = np.broadcast_to(
            np.asarray(is_terminal, dtype=bool) | np.asarray(truncated, dtype=bool),
            lanes.shape,
        )
        self.append_transition(
            action, reward, is_terminal, truncated, new_observation, lanes=lanes,
        )
        if reset_observations is not None:
            self.append_initial(reset_observations, lanes=lanes[closed])

    def sample(self, batch_size, *, replace=False):
        return self.backend.gather(self.index.sample(batch_size, replace=replace))

    def clear(self):
        self.index.clear()

    def __len__(self):
        return len(self.index)

    def __bool__(self):
        return bool(len(self))
