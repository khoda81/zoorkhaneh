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

env = gymnasium.make("LunarLander-v3")
agent = DQN(
    action_space=env.action_space,
    observation_space=env.observation_space,
)

evaluate(env, agent, steps=100_000, train=True)
```

See the full example for custom Q-networks, checkpointing, learning-rate scheduling, and Weights & Biases logging.

## Development

Python 3.13+ and uv. Choose the CPU or CUDA extra (mutually exclusive):

```bash
uv sync --extra cuda
uv run --extra cuda --no-sync pytest -q
```

For CPU-only installations, replace `cuda` with `cpu`. CUDA uses the
PyTorch cu128 wheel index, matching Jirak. The first sync generates
`uv.lock` if it is absent; commit the generated lockfile. Subsequent
syncs can use `--locked`. The legacy example needs the optional
`example` extra (Box2D, Weights & Biases and lovely-tensors).

## License

MIT — see [`LICENSE`](./LICENSE).


## Linked replay

`ReplayMemory` now separates CPU trajectory topology (`ReplayIndex`) from
payload storage (`TorchReplayStorage`). Payload arrays and the reverse index have shape `(rows, lanes, ...)`;
each lane is an independent ring. Capacity counts records (including reset observations), not transitions.
Capacity must be divisible by the number of lanes, with at least two records
per lane. `len(replay)` counts sampleable transitions.

Call `append_initial` after reset, and `append_transition(action, reward,
is_terminal, truncated, next_observation)` after a step. For vector
environments, pass `lanes=N` at construction, batch the arguments, and use
`lanes=indices` for reset subsets. Terminal/truncation flags must be on CPU;
terminal observations must be provided before resetting. The stored
`is_terminal` controls bootstrapping independently from the structural
link mask (derived from the sparse reverse index). Truncation closes a
lane but is not retained in the payload. `append_step` records a full
vector step and optionally the compact batch of reset observations for
closed lanes in ascending lane order. Its post-action observations must
include the actual final observations, not the reset observations. Sample without replacement by default, or pass
`replace=True` for TD3-style replay. `sample` returns the existing MapStorage
format, with an `observation` field and `new_observation` at the destination.

The Torch backend transfers sample indices through a bounded pool of pinned
host buffers on CUDA. It assumes a single owning thread and CUDA stream
for writes and sampling; cross-stream mutation needs explicit coordination.
The CPU index is independent of the payload backend. A different backend
can implement `write(indices, values)`, `gather(indices)`, and `to(device)`
and be injected via `storage_class(space, shape, device)`. Batched writes
use (row, lane) coordinates; samples use (source_row, destination_row, lane).
The dense sampling pool uses NumPy flat IDs, with a 2D sparse reverse
index. Both use int32 when capacity fits, and no separate link array is kept.

This changes the replay format; old pickled ReplayMemory objects are not
migrated. DQN is updated to use the new sampling API. A separate tensor-native TD3 learner is available below.

After syncing the CUDA environment:

    uv run --extra cuda --no-sync pytest -q tests/test_replay.py
    uv run --extra cuda --no-sync python -m benchmarks.replay --device cuda
    uv run --extra cuda --no-sync python -m benchmarks.replay --device cpu

The benchmark compares the old scan/permutation approach to the new CPU
sparse-set index plus payload gather, and measures vectorized index
maintenance separately. It does not measure asynchronous optimizer overlap
or full collection throughput.


## TD3

The learner owns the actor, two critics, their targets, Adam optimizers,
and delayed-update counter. It does not own replay, an environment,
exploration or logging. Inputs are already on its device. Both the actor
output and critic action input use normalized [-1, 1] coordinates.
For environments with other action bounds, scale actions before stepping
the environment and record the normalized actions in replay (with a
normalized replay action space).

```python
from general_q.agents import TD3, TransitionBatch

learner = TD3(33, 6, device="cuda", gamma=1)
# replay contains normalized actions and lives on the same device
batch = TransitionBatch.from_replay(replay.sample(256, replace=True))
metrics = learner.update(batch)  # detached device tensors
action = learner.act(observations)  # normalized, no host transfer
```

The default network is a ReLU MLP (400, 300) with a tanh actor.
CUDA uses fused Adam by default; CPU uses ordinary Adam. The actor and
target networks update every two critic updates. Truncated transitions
bootstrap. The default discount is 0.99; specify gamma=1 for TERM.
Callers must supply float32 inputs, bool terminal flags and correctly
normalized actions; there are no per-minibatch host-side value checks.
Metrics are not converted to scalars inside the learner.
Save `learner.state_dict()` and reconstruct the same architecture and
hyperparameters before restoring; environment, replay and RNG state
are not part of this checkpoint.

    uv run --extra cuda --no-sync pytest -q
    uv run --extra cuda --no-sync python -m benchmarks.td3 --device cuda

Optional SB3 numerical reference test (SB3 is not a runtime dependency):

    uv run --extra cuda --with stable-baselines3==2.9.2 pytest -q tests/test_td3.py

This is a learner, not yet a managed training adapter for Jirak.
