# Zoorkhaneh

JAX-native asynchronous RL runtime. The only learner is the Gaussian
latent-conditioned discrete action-value network, with full one-step
Bellman residual gradients and a shared latent across each temporal window.
Historical algorithms and their experiments remain in Git history.

## Run

The Rust runtime is the sole training scheduler. It embeds Python/JAX for
the learning engine and can run a finite offline budget or a persistent
database-controlled trainer. Collection and viewing are independent processes.

    uv sync --extra cuda --extra lunar

See [the native runtime example](#embedded-rust-runtime) and
[the local control plane](rust/control/README.md) for online collection,
training control and the live dashboard.

The CNN uses 32x32 grayscale observations, three strided convolutions
and two 256-wide dense layers. The MLP uses two 64-wide dense layers.
Both use one Gaussian latent explicitly, defined in their model modules.
The learner evaluates T+1 observations for T one-step residuals,
masking invalid edges and suppressing bootstrap at termination.
Loss is averaged over all candidate edges, including zero contributions
from invalid ones. Undiscounted training is allowed, but zero-reward cycles
can admit suboptimal zero-residual solutions.

## Module structure

Both Python packages live under `python/`: `zoorkhaneh/` contains the
learning implementation, and `scripts/` contains executable entry points. Existing model module names are unchanged.

- algorithms/discrete.py: single-example encoder/decoder contracts, action
  selection, latent sampling, and residual loss. Parameters are explicit pytrees.
- models/: example Python model definitions, independently replaceable.
  Supply any importable module with make_policy(observation_space, num_actions).
- engine/learner.py: compiled update chunks, gradients and optimizer state.
- collectors/gymnasium.py: shared action coordinates and actor snapshots.
- collectors/stream.py: experience transport.
- engine/replay.py: flat device-resident node ring, rejection-free temporal sampling.
- engine/trainer.py: single-owner Trainer and policy state, with no environment or scheduler dependency.
- engine/replay_runtime.py: synchronous replay ownership, ingestion, sampling and snapshots.
- experience.py: shared experience data contract.
- actor_io.py, replay_io.py: portable actor and replay persistence.
- python/scripts/collect.py, view.py, record.py, send_replay.py: independent clients.
- python/scripts/run_rust.py: native launcher and trainer construction.
- rust/runtime/: native scheduler and experience/policy services.
- rust/control/: SpaceTimeDB control plane.

Online collection and learning run independently. The native runtime bounds
outstanding learner scans. Offline training consumes a frozen replay archive
with the same learner. CUDA CLI enables WHILE command-buffer capture on detected
Linux NVIDIA systems unless explicitly overridden. Mutable replay remains opt-in.

## Model modules

A model module exports make_policy(observation_space, num_actions) returning a DiscretePolicy, e.g.:

```python
import gymnasium as gym
from typeguard import typechecked

from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import IdentityEncoder, DenseDecoder

@typechecked
def make_policy(observation_space: gym.spaces.Box, num_actions: int) -> DiscretePolicy:
    return DiscretePolicy.create(
        num_actions, IdentityEncoder(observation_space.shape),
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim, latent_dim, n, (128, 128)),
        latent_dim=1,
    )
```

The model factory receives the Gymnasium observation space, not just its shape.
Use @typechecked to enforce the factory's annotated space type at runtime.
The existing CLI still supports flat Box observations and discrete actions only.
Encoder and decoder each implement init(rng_key) and apply(params, ...).
Single-example inputs use their natural shapes; batching is composed with
jax.vmap. Do not mutate the policy definition while compiled operations
use it. Keep model modules stable for snapshot compatibility.

## Live viewer and persistence

    uv run python -m scripts.view --actor-path actor.npz

Add --sample to sample a latent each step, or --latent-per-episode to
hold one latent for an entire episode. Greedy evaluation averages action
values across deterministic latent samples. The viewer stays CPU-only
and hot-reloads complete snapshots.

The native runtime currently supports actor-only snapshots (weights-only warm
starts) and portable replay archives. Full learner checkpoints, optimizer-state
resume, built-in evaluation and W&B reporting are not implemented in the native
runtime; the former Python-only implementation is available in Git history.

Version 3 snapshots identify an importable model module and preserve the Box observation space (shape, dtype and bounds). Version 2 shape-only snapshots are still readable. Known native
latent-q MLP (64,64) and CNN (256,256), both with latent_dim=1, have
a version-1 compatibility path. Other legacy layouts require the old
branch or explicit conversion. Only load trusted snapshots
because model module names identify executable Python code.

Replay archives keep their portable format. Terminal next_obs is a zero
placeholder; bootstrapping successors are preserved. In the native flat ring,
each live stream owns a head and advances independently. A terminal edge can
share its successor node with the reset observation; a truncated episode keeps
the real bootstrappable successor followed by an unlink. Native --lane-capacity
means total ring capacity, not capacity per collector.

## Tests

    uv run pytest -q
    uv run --extra cuda python -m scripts.benchmarks.replay --device gpu --gamma 0.99 --lr 0.003 --lane-capacity 31250 --lanes 32 --batch-size 256 --chunk 32 --iterations 100 --update-chunk 16

The replay benchmark above exercises the retained lane-based replay backend,
not the native stream ingestion path.


## Cumulative reward precision

    uv run python -m scripts.benchmarks.reward_precision --steps 100000 --seed 0 --env CartPole-v1 --env Pendulum-v1
    uv run --extra lunar python -m scripts.benchmarks.reward_precision --steps 100000 --seed 0 --env LunarLander-v3

The probe compares recovered float32 immediate rewards with their original
float32 values on random-policy trajectories. It reports both the previous
per-episode rebasing and the new truncation-only rebasing. Errors depend on
policy, reward distribution and the number of transitions between invalid
edges. A ring wrap does not reset cumulative rewards.


## Standalone engine

The Python engine can be constructed without creating an environment. It
owns exactly one policy, optimizer (and optimizer state), and replay runtime.
The policy owns the static model definition, model specification and weights.
Calls must be serialized by the engine's owner; device execution remains
asynchronous and the compiled update scan still samples replay on-device.

```python
engine.replay.append(events)  # ordered (stream, Message | None) events
state, metrics = engine.update(128)

policy = engine.policy_snapshot(include_optimizer=True)
buffer = engine.replay.snapshot()

engine.restore_policy(policy)
engine.replay.restore(buffer)
```

Policy-only snapshots reset optimizer moments on restoration. Optimizer-inclusive
snapshots also restore the learner PRNG and require the same optimizer definition.
Replay snapshots own their buffers, including when appends use donation or Refs.
HeadReplay maintains exact host-side valid-edge counts, avoiding a device
synchronization in the update loop. The Rust runtime is the sole training
orchestrator.

The engine imports no bundled algorithms or model factories. A custom algorithm
only needs `init(key)` and `loss(params, batch, key, gamma)`, with arbitrary
JAX parameter pytrees and the shared temporal experience contract. The engine uses those methods directly, without a base class or protocol.
The native CLI's model factory validates the concrete DiscretePolicy.
The current learner remains scalar-loss/Optax based; algorithms requiring other
update semantics are not yet supported.


## Embedded Rust runtime

The Cargo workspace contains one executable. It embeds the installed Python
package through PyO3; Python still owns JAX buffers, replay and optimization.
Rust owns the update target, chunk scheduling and completion reporting.
The standalone executable remains a useful finite-budget regression and benchmark.
There is no network connection, database, collector or Python training loop.

Install a Rust toolchain and use the uv environment to build and launch:

    uv sync --extra cuda
    uv run python -m scripts.run_rust 10000 128 trained.npz --load-replay demo.npz --lane-capacity 65536 --batch-size 64 --temporal-size 8 --gamma 0.99 --lr 0.003 --optimizer adam --seed 42 --device gpu initialization:load-actor --initialization.path actor.npz

The three positional arguments are target updates, update chunk, and output
actor path. The actor and replay must describe the same environment. Capacity
must fit the full archive in one frozen stream. This is a weights-only
warm start, with a fresh optimizer and PRNG; actor output has the new run's
completed update count. The launcher passes the active Python environment
and library path to Cargo/CPython, rather than relying on a global Python.
It constructs the existing Python Trainer using the same Tyro/Pydantic
configuration conventions as the other Python commands.
Choose CPU with --device cpu. The CUDA extra is unnecessary for CPU-only runs.

The loop dispatches at most two scans and retires them in order, preserving
the last partial chunk. Progress measures completed optimizer updates;
throughput includes first-time JAX compilation but excludes saving the actor.
The `zoorkhaneh` console entry point invokes the native launcher as well.

To run the cross-language integration test (requires Cargo):

    ZOORKHANEH_TEST_RUST=1 uv run pytest -q tests/test_embedding.py

## Local SpacetimeDB control plane

See [rust/control/README.md](rust/control/README.md) for the database-controlled
runtime, which subscribes to an absolute training target and reports progress.
