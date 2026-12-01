from general_q.agents.base import NAMES, Agent
from general_q.agents.dqn import DQN
from general_q.agents.replay_index import ReplayIndex
from general_q.agents.replay_memory import ReplayMemory
from general_q.agents.td3 import TD3, TransitionBatch

# TODO add api to make it easier to record human gameplays
# TODO maybe a Human agent to record human gameplays

__all__ = [
    "NAMES",
    "Agent",
    "DQN",
    "ReplayMemory",
    "ReplayIndex",
    "TD3",
    "TransitionBatch",
]
