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
            truncated=spaces.Box(low=0, high=1, shape=(), dtype=bool),
            new_observation=observation_space,
        )
        self.backend = storage_class(space, capacity, device)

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
        slots = self.index.next_slots(lanes)
        # Initial records have no incoming action or reward and are never
        # sampled as destinations.
        self.backend.write(int(slots[0]) if scalar else slots, {
            "new_observation": new_observation,
        })
        self.index.append(lanes, initial=True)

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
        slots = self.index.next_slots(lanes)
        self.backend.write(int(slots[0]) if scalar else slots, {
            "action": action,
            "reward": reward,
            "is_terminal": bool(terminal[0]) if scalar else terminal.copy(),
            "truncated": bool(cutoff[0]) if scalar else cutoff.copy(),
            "new_observation": new_observation,
        })
        self.index.append(lanes, initial=False, closed=terminal | cutoff)

    def sample(self, batch_size, *, replace=False):
        return self.backend.gather(self.index.sample(batch_size, replace=replace))

    def clear(self):
        self.index.clear()

    def __len__(self):
        return len(self.index)

    def __bool__(self):
        return bool(len(self))
