# Zoorkhaneh / general-q

An experimental Python toolkit for reinforcement-learning agents and training loops.

The repository is named **Zoorkhaneh**; the Python package is still published/imported as `general_q`. The code includes agent abstractions, DQN, Gymnasium integration, evaluation/training helpers, serialization utilities, and experiment logging support.

> **Status:** alpha / research code. This is a personal experimentation library rather than a stable general-purpose RL framework.

## Example

The included [`example.py`](./example.py) shows a complete Gymnasium training setup:

```python
import gymnasium

from general_q.agents import DQN
from general_q.utils import evaluate

env = gymnasium.make("LunarLander-v2")
agent = DQN(
    action_space=env.action_space,
    observation_space=env.observation_space,
)

evaluate(env, agent, steps=100_000, train=True)
```

See the full example for custom Q-networks, checkpointing, learning-rate scheduling, and Weights & Biases logging.

## Development

The project is configured as a Poetry package for Python 3.9+.

```bash
poetry install
poetry run pytest
```

## License

MIT — see [`LICENSE`](./LICENSE).


## Linked replay

`ReplayMemory` now separates CPU trajectory topology (`ReplayIndex`) from
payload storage (`TorchReplayStorage`). Each lane is an independent ring;
capacity counts records (including reset observations), not transitions.
Capacity must be divisible by the number of lanes, with at least two records
per lane. `len(replay)` counts sampleable transitions.

Call `append_initial` after reset, and `append_transition(action, reward,
is_terminal, truncated, next_observation)` after a step. For vector
environments, pass `lanes=N` at construction, batch the arguments, and use
`lanes=indices` for reset subsets. Terminal/truncation flags must be on CPU;
terminal observations must be provided before resetting. The stored
`is_terminal` controls bootstrapping independently from the structural
`linked` mask. Sample without replacement by default, or pass
`replace=True` for TD3-style replay. `sample` returns the existing MapStorage
format, with an `observation` field and `new_observation` at the destination.

The Torch backend transfers sample indices through a bounded pool of pinned
host buffers on CUDA. It assumes a single owning thread and CUDA stream
for writes and sampling; cross-stream mutation needs explicit coordination.
The CPU index is independent of the payload backend. A different backend
can implement `write(indices, values)`, `gather(indices)`, and `to(device)`
and be injected via `storage_class`.

This changes the replay format; old pickled ReplayMemory objects are not
migrated. DQN is updated to use the new sampling API. No TD3 learner yet.

From a Python environment with torch, gymnasium, numpy, tqdm and pytest:

    python -m pytest -q tests/test_replay.py
    python -m benchmarks.replay --device cuda
    python -m benchmarks.replay --device cpu

The benchmark compares the old scan/permutation approach to the new CPU
sparse-set index plus payload gather, and measures vectorized index
maintenance separately. It does not measure asynchronous optimizer overlap
or full collection throughput.
