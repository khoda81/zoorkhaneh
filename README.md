# Zoorkhaneh

JAX-native asynchronous RL runtime. The only learner is the Gaussian
latent-conditioned discrete action-value network, with full one-step
Bellman residual gradients and a shared latent across each temporal window.
Historical algorithms and their experiments remain in Git history.

## Run

Python owns the learner and scheduling loop. A Rust PyO3 extension provides
native TCP experience ingress, HTTP policy downloads and SpaceTimeDB control.
Collection and viewing are independent processes.

    uv sync --extra cuda --extra lunar
    uv run --no-sync python -m scripts.build_native

See [the local control plane](rust/control/README.md) for online collection,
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
- actor_io.py: portable actor snapshots.
- python/scripts/collect.py, play.py: independent collector and interactive player.
- python/scripts/train.py: unified CLI and trainer construction.
- engine/scheduler.py: single-owner scheduling, policy and telemetry workers.
- python/scripts/build_native.py: explicit native extension build.
- rust/runtime/: native experience/policy transport primitives.
- rust/control/: SpaceTimeDB control plane.

Online collection and learning run independently. The Python scheduler bounds
outstanding learner scans. CUDA CLI enables WHILE command-buffer capture on detected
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
The CLI supports Box observations and nested Dict (string keys) / Tuple spaces
with Box or Discrete leaves, plus zero-based discrete actions. Replay stores a
native-dtype PyTree with shared node indices. The MLP independently embeds Box
leaves with 64-wide SiLU projections and Discrete leaves with learned embedding
tables, then sums the embeddings. Ordinary Box models keep their existing
architecture. Discrete observations retain their category IDs (including a
nonzero start) as int32, even when Gymnasium emits int64; out-of-range IDs are
rejected by the Gym-facing producer. Other space types, including Text, need
an environment adapter. 64-bit Box leaves require JAX x64 support.
The existing wire schema describes storage shapes and dtypes; semantic
Discrete ranges are checked by actor/environment compatibility, not TCP.

The environment ID belongs to actor metadata and the launcher, not to the
experience protocol or scheduler. The player and collector use the actor
environment by default; `--env` overrides it with a warning and a space check.
Loading an actor in the trainer likewise accepts `--initialization.env` as
an optional override.
Encoder and decoder each implement init(rng_key) and apply(params, ...).
Single-example inputs use their natural shapes; batching is composed with
jax.vmap. Do not mutate the policy definition while compiled operations
use it. Keep model modules stable for snapshot compatibility.

Custom standalone Python files can be passed directly:

    --initialization.model ./experiments/my_model.py

The file exports the same `make_policy(observation_space, num_actions)` factory.
The launcher resolves its absolute path and records the SHA-256 of its source in
the actor. Play, collect, and actor loading automatically resolve and verify that
file, including on subsequent policy refreshes. The file must exist at the same
path in all processes; snapshots do not contain or transfer source code. Only the
specified file is hashed, not its imports. Use normal importable modules for
shared dependencies (or put their directory on PYTHONPATH). Editing the file
requires a fresh model or restoring the original source to load old snapshots.
As with module-based models, only use trusted actor snapshots.

## Interactive player and persistence

### Dashboard player

Run the dashboard in one terminal and the Python player in another.

```sh
cd dashboard
bun install
bun run dev
```

```sh
uv run --extra human python -m scripts.play --web --fps 0
```

Open [Player](http://localhost:8090/#player). The default source is the local
trainer. Use `--actor-path actor.npz` for a file or `--policy-url URL` for a
different trusted policy service. If a legacy snapshot lacks a discount, supply
its training value with `--gamma`. Set `--device gpu` with the CUDA extra for
GPU inference. The browser never loads model code.

Each connected tab has its own Gymnasium environment, latent stream and recorder.
Switching to Training or leaving the window pauses the player. Disconnecting
discards that tab's episode. The Python process listens on loopback port 8082
and accepts dashboard origins on localhost or 127.0.0.1 port 8090. The browser
requests one frame at a time. JPEG compression applies only to the rendered
image. Training, recording and re-evaluation use the original observations.

- <kbd>Space</kbd> toggles playback. <kbd>Enter</kbd> advances one step.
  Set a fractional FPS, zero to pause, or use <kbd>F4</kbd> for uncapped
  playback (`--fps inf`). The default is the environment's render rate.
- Press an action key to override, including while paused. Click a binding
  and press a new key, <kbd>Backspace</kbd> to unbind or <kbd>Esc</kbd> to
  cancel. Set initial bindings with `--keys '{"a":0,"d":1,"a+d":2}'`.
  <kbd>F1</kbd> toggles recording all steps and <kbd>F2</kbd> toggles overrides.
- Each qbar maps a standard normal latent coordinate to its percentile.
  Dragging any coordinate pins the vector. The yellow robot marks the agent,
  the green person marks an override, and both turn green on agreement.
  Hover over a marker or binding for Q and the gap $g=\max_a Q(s,a,z)-Q(s,a_t,z)$.
  The marker sits at $2^{-g/m}$ with an editable midpoint $m$ in return units.
  The first separated frame initializes $m$ to the median positive gap.
- **Live Q** shows the next decision and evaluates human moves. Turn it off
  to bypass model inference during overrides. Automated moves still need the actor.
  Missing evaluations break both history traces. Each new measured segment
  starts its own sum.
- **Keep from reset** retains the next episode's observations in Python.
  Check it and press **Reset**. Retained episodes pause at the end. Pause at
  any time and choose **Re-evaluate** to batch the stored observations under
  the displayed policy and latent, including skipped overrides. **Back to live**
  restores the original estimates. This costs memory proportional to episode
  length and observation size. It is independent of sending experience to replay.

The solid line accumulates $\delta_t=r_t+\gamma V(s_{t+1},z_t)-Q(s_t,a_t,z_t)$.
The dashed line accumulates $\delta_t-g_t$. Both terms use the same policy and
latent on both sides of each transition. Termination sets the bootstrap to zero.
Truncation preserves the actual successor. Discounted mode weights each term by
$\gamma^t$, while equal weight keeps later residuals visible without changing
the discount inside $\delta_t$. With a fixed evaluator, the discounted dashed
line measures the change in predicted episode return since reset. Across policy
or latent changes it excludes jumps due to switching evaluators. Hover for
the policy version and latent used at each step.

### Desktop player

    uv run --extra human python -m scripts.play --actor-path actor.npz

Choose `--latent-mode episode` (default), `step`, or `constant`. Episode draws
a standard normal $z$ at reset. Step draws for each decision, including human
overrides. Constant starts at zero or freezes the current draw when selected
in the player. Switching to a sampling mode draws immediately. Use the buttons
or <kbd>F5</kbd> to change mode.

Each latent coordinate has its own slider. Position is the Gaussian
percentile $p$, so $z = \Phi^{-1}(p)$ and the center is zero. Dragging one
slider freezes the vector and changes only that coordinate. Amber markers
show the previous action's latent. Scroll over the sliders for more coordinates.
<kbd>F6</kbd> and <kbd>F7</kbd> adjust the hovered slider by 0.1 percentile
point, or the first visible slider if none is hovered.

**Actions** shows the current observation's $Q(s,a,z)$ and gap
$g_a = \max_b Q(s,b,z) - Q(s,a,z)$, including while paused. Each marker sits
at $m/(m+g_a)$, with the best action on the right. If all Q values change by
the same amount, the markers stay put. Scroll over the rows for more actions.
The yellow robot marks the agent's pick. Hold an action key to see your
override in green. When you agree, both icons share one green row.

**Midpoint gap** $m$ starts at the median positive gap on the first frame
with any separation. Click the field or press <kbd>Tab</kbd> to set it in
return units. Enter a positive finite number such as `0.05` or `5e-2`.
<kbd>Enter</kbd> applies the edit and <kbd>Esc</kbd> cancels it. Custom
action bindings take priority over <kbd>Tab</kbd> and <kbd>F5</kbd> through
<kbd>F7</kbd> outside the field.

**Last action** keeps both picks from the previous step, even after you
release the key. Its metrics use the action taken, the original weights and
latent, and the real successor before any reset. The bootstrap is zero at termination
and the successor maximum otherwise, including at truncation. New trainer snapshots carry the
discount used to compute the sampled TD residual
$r + \gamma \, \mathrm{bootstrap} - Q(s,a,z)$. For older snapshots without
the discount, supply it with `--gamma` when playing or collecting.
The first decision has no previous transition. After a reset, the last move
is labeled terminal or truncated. Step mode needs a second evaluation of
nonterminal successors for the next draw.

Hover over a control for its shortcut. The player starts on CPU and
refreshes snapshots in the background. Mapped
keys override the policy while keeping the Q display live. <kbd>Space</kbd>
pauses or resumes. While paused, press an action key for a human step or
<kbd>Enter</kbd> for a policy step. Hold <kbd>Enter</kbd> to run with overrides.
<kbd>F1</kbd> records all experience and <kbd>F2</kbd> records only overrides.
Press the active recording key to stop. Recording starts off. <kbd>F3</kbd>
cycles devices, <kbd>F4</kbd> toggles turbo and <kbd>Esc</kbd> exits.

The native runtime currently supports actor-only snapshots (weights-only warm
starts). Replay persistence is not implemented. Full learner checkpoints, optimizer-state
resume, built-in evaluation and W&B reporting are not implemented in the native
runtime; the former Python-only implementation is available in Git history.

New snapshots use format 5 for every model. They store the training discount,
observation metadata and any direct model file reference with its source hash.
Older formats 2–5 remain readable with a supplied discount when needed. Known native
latent-q MLP (64,64) and CNN (256,256), both with latent_dim=1, have
a version-1 compatibility path. Other legacy layouts require the old
branch or explicit conversion. Only load trusted snapshots
because model module names identify executable Python code.

Each live experience stream owns a head and advances independently in one
flat ring. Rewards are stored directly on their outgoing edges, alongside
actions and topology; no cumulative reward reconstruction is needed.
A terminal edge can share its successor node with the reset
observation; a truncated episode keeps the real bootstrappable successor
followed by an unlink. --capacity means total ring capacity.

## Tests

    uv run pytest -q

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
engine.restore_policy(policy)
```

Policy-only snapshots reset optimizer moments on restoration. Optimizer-inclusive
snapshots also restore the learner PRNG and require the same optimizer definition.
In-memory replay inspection snapshots own their buffers, including when appends use donation or Refs.
HeadReplay maintains exact host-side valid-edge counts, avoiding a device
synchronization in the update loop. Only the Python scheduler owns mutable
trainer and replay state.

The engine imports no bundled algorithms or model factories. A custom algorithm
only needs `init(key)` and `loss(params, batch, key, gamma)`, with arbitrary
JAX parameter pytrees and the shared temporal experience contract. The engine uses those methods directly, without a base class or protocol.
The native CLI's model factory validates the concrete DiscretePolicy.
The current learner remains scalar-loss/Optax based; algorithms requiring other
update semantics are not yet supported.


## Local SpacetimeDB control plane

See [rust/control/README.md](rust/control/README.md) for the database-controlled
runtime, which subscribes to an absolute training target and reports progress.
