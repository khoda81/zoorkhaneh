# Zoorkhaneh

JAX-native asynchronous RL runtime. The only learner is the Gaussian
latent-conditioned discrete action-value network, with full one-step
Bellman residual gradients and a shared latent across each temporal window.
Historical algorithms and their experiments remain in Git history.

## Run

    uv sync --extra cuda --extra lunar --extra wandb
    uv run zoorkhaneh --env LunarLander-v3 --model zoorkhaneh.models.mlp --device gpu --envs 8 --lane-capacity 125000 --batch-size 128 --gamma 0.99 --lr 0.003 --optimizer adam --collect-chunk 32 --update-chunk 128 --publish-seconds 1 --log-seconds 2 --steps 1000000 --eval-every 5000 --eval-episodes 10 --wandb

For the existing discrete grayscale CarRacing experiment:

    uv run zoorkhaneh --env zoorkhaneh.envs:CarRacingCNN-v3 --model zoorkhaneh.models.carracing --device gpu --envs 8 --lane-capacity 8192 --batch-size 64 --gamma 0.99 --lr 0.003 --optimizer adam --collect-chunk 32 --update-chunk 128 --publish-seconds 1 --log-seconds 2 --steps 1000000 --checkpoint-every 10000 --actor-path actor.npz --checkpoint-path run.ckpt --wandb

The CNN uses 32x32 grayscale observations, three strided convolutions
and two 256-wide dense layers. The MLP uses two 64-wide dense layers.
Both use one Gaussian latent explicitly, defined in their model modules.

New runs require explicit experiment and runtime parameters, including
--gamma, --lr, --optimizer, --lane-capacity, --batch-size,
--collect-chunk, --update-chunk, --publish-seconds and --log-seconds.
One environment lane is the default; device selection defaults to JAX's automatic backend.
Collection samples the latent-conditioned policy without epsilon exploration or warmup.
Learning requires at least one valid transition; window starts are sampled
with replacement. --temporal-size (default 1) controls the number of
one-step residuals per window; batch-size counts independent windows.
The learner evaluates T+1 observations for T residuals, masking invalid
edges and suppressing bootstrap at termination. Loss is averaged over all
candidate edges, including zero contributions from invalid ones.
Online runs require --steps; offline runs require --offline-updates instead.
Evaluation is opt-in (--eval-episodes, optionally --eval-every).
Checkpoints are final-only unless --checkpoint-every is supplied.
The commands above are examples, not implicit defaults.
Undiscounted training (--gamma 1) is allowed, but zero-reward cycles can
admit suboptimal zero-residual solutions. Resume inherits the saved discount.

Unless --seed is supplied, training and the viewer choose a random
32-bit seed from OS entropy and print it. Training records the resolved
seed in checkpoints and W&B configuration. Resuming restores the original
seed, learner RNG and optimizer; collection starts with independent
restart streams. Explicit seeds reproduce random streams, not asynchronous
scheduling.

Trainer and viewer configurations are strict Pydantic dataclasses.
Field annotations declare numeric bounds; cross-field relationships are
validated separately. Tyro still supplies the command line, and standard
dataclass operations (asdict, replace) continue to work.

## Module structure

Both Python packages live under `python/`: `zoorkhaneh/` contains the
learning implementation, and `scripts/` contains executable entry points. Existing model module names are unchanged.

- algorithms/discrete.py: single-example encoder/decoder contracts, action
  selection, latent sampling, and residual loss. Parameters are explicit pytrees.
- models/: example Python model definitions, independently replaceable.
  Supply any importable module with make_policy(observation_space, num_actions).
- engine/learner.py: compiled update chunks, gradients and optimizer state.
- collectors/gymnasium.py: CPU environments and independent inference snapshots.
- engine/replay.py: flat device-resident node ring, rejection-free temporal sampling.
- engine/trainer.py: single-owner Trainer and policy state, with no environment or scheduler dependency.
- engine/replay_runtime.py: synchronous replay ownership, ingestion, sampling and snapshots.
- experience.py: shared experience data contract.
- runtime.py: existing experiment orchestration over the standalone engine.
- actor_io.py, checkpoint.py, replay_io.py: separate persistence formats.
- progress.py: reporting.
- python/scripts/train.py, view.py, record.py: executable entry points.
- python/scripts/run_rust.py: native launcher and offline trainer construction.

Online collection and learning run independently, with bounded incoming
chunks and at most two learner scans in flight. Offline training consumes
a frozen replay archive with the same learner. CUDA CLI enables WHILE
command-buffer capture on detected Linux NVIDIA systems unless explicitly
overridden; update chunk size is chosen explicitly. Mutable replay remains opt-in.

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

    uv run zoorkhaneh --resume run.ckpt --steps 2000000

The target step count is cumulative. Periodic and final checkpoints
preserve network parameters, optimizer, learner PRNG, exact ring and
counters. Online simulator episodes restart with unlinked reset nodes.
Ctrl+C keeps the last successful checkpoint. Use --checkpoint-path
to choose another output, --checkpoint-every 0 for final-only writes.
Use --init-actor actor.npz for a weights-only warm start.

Version 3 snapshots identify an importable model module and preserve the Box observation space (shape, dtype and bounds). Version 2 shape-only snapshots are still readable. Known native
latent-q MLP (64,64) and CNN (256,256), both with latent_dim=1, have
a version-1 compatibility path. Other legacy layouts require the old
branch or explicit conversion. Only load trusted checkpoints/snapshots
because model module names identify executable Python code.

Replay archives (--load-replay, repeatable; --save-replay) keep their
portable format. Terminal next_obs is now a zero placeholder since terminal
observations are not retained; bootstrapping successors are preserved.
The new flat ring has equally spaced heads advancing one node per tick.
A terminal step stores the reset observation with the cumulative reward
carried forward; a nonterminal truncation stores the real successor and
uses a single invalid reset tick to rebase the cumulative reward. Reported
environment steps count actual actions, not padding ticks.
Version 3 checkpoints store the flat ring; versions 1 and 2 are migrated
by rotating each legacy lane and flattening it without discarding edges. For frozen replay, --offline-updates gives the total learner
update budget. Replay lane capacity counts nodes per collector stream, including reset
nodes. Total allocation is lane_capacity * envs. Minimum lane capacity is two;
a truncation reset tick can temporarily leave a two-node ring empty.
Truncation still bootstraps.
Old checkpoints storing total capacity are migrated automatically; for new
commands replace --capacity N with --lane-capacity (N / envs).

## Tests

    uv run pytest -q
    uv run --extra cuda python -m scripts.benchmarks.replay --device gpu --gamma 0.99 --lr 0.003 --lane-capacity 31250 --lanes 32 --batch-size 256 --chunk 32 --iterations 100 --update-chunk 16

The scheduling/collector topology is unchanged by the configuration refactor.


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
engine.replay.append(experience)  # existing time-major Step chunk
state, metrics = engine.update(128)

policy = engine.policy_snapshot(include_optimizer=True)
buffer = engine.replay.snapshot()

engine.restore_policy(policy)
engine.replay.restore(buffer)
```

Policy-only snapshots reset optimizer moments on restoration. Optimizer-inclusive
snapshots also restore the learner PRNG and require the same optimizer definition.
Replay snapshots own their buffers, including when appends use donation or Refs.
ReplayRuntime maintains exact host-side valid-edge counts, avoiding a device
synchronization in the update loop. The existing training CLI and file formats
remain intact; its orchestration is now in runtime.py. A control interface,
independent stream registration and transport are subsequent layers, not
implemented by this synchronous engine.

The engine imports no bundled algorithms or model factories. A custom algorithm
only needs `init(key)` and `loss(params, batch, key, gamma)`, with arbitrary
JAX parameter pytrees and the shared temporal experience contract. The engine uses those methods directly, without a base class or protocol.
The existing CLI's model factory continues to validate the concrete DiscretePolicy.
The current learner remains scalar-loss/Optax based; algorithms requiring other
update semantics are not yet supported.


## Embedded Rust runtime (initial offline milestone)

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
The original online Python CLI remains unchanged.

To run the cross-language integration test (requires Cargo):

    ZOORKHANEH_TEST_RUST=1 uv run pytest -q tests/test_embedding.py

## Local SpacetimeDB control plane

See [rust/control/README.md](rust/control/README.md) for the database-controlled
runtime, which subscribes to an absolute training target and reports progress.
