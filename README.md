# Zoorkhaneh

JAX-native asynchronous RL runtime. The default discrete model uses full
one-step Bellman residual gradients and a shared latent across each temporal
window. [AIM](experiments/aim/README.md) trains a joint Gaussian action-value
model by predicting masked Bellman equations.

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
Loss is averaged over valid edges. An empty sample advances the random
stream and update counter while preserving weights and optimizer state. Undiscounted training is allowed, but zero-reward cycles
can admit suboptimal zero-residual solutions.

## Module structure

Both Python packages live under `python/`: `zoorkhaneh/` contains the
learning implementation, and `scripts/` contains executable entry points. Existing model module names are unchanged.

- algorithms/discrete.py: single-example encoder/decoder contracts, action
  selection, latent sampling, and residual loss. Parameters are explicit pytrees.
- models/: example Python model definitions, independently replaceable.
  Supply any importable module with `make_policy(key, observation_space, num_actions, *, p)`.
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

A model module exports `make_policy(key, observation_space, num_actions, *, p)`. The bundled `DiscretePolicy`, [`BellmanPolicy`](experiments/bellman/README.md) and [`AIMPolicy`](experiments/aim/README.md) implement the same rollout interface.

```python
from math import prod

import gymnasium as gym
import jax
from typeguard import typechecked

from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import DenseDecoder, IdentityEncoder


@typechecked
def make_policy(
    key: jax.Array, observation_space: gym.spaces.Box, num_actions: int, *, p: float
) -> DiscretePolicy[jax.Array]:
    encoder = IdentityEncoder(prod(observation_space.shape))
    decoder = DenseDecoder.create(key, encoder.embed_dim + 1, (128, 128), num_actions)
    return DiscretePolicy(encoder, decoder, p)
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

The policy owns $p \in [0,1]$, the fraction removed from the successor value
per step. Pass `--p 1e-2` to retain 99% of that value. Use `--p 0` for
undiscounted returns or `--p 1` for immediate rewards only. Rewards keep
their original scale. For a chosen action value $q$ and successor maximum
$v$ (zero at termination), the learner computes

$$
\delta = (v-q) + (r-pv).
$$

This keeps the small correction explicit even when $1-p$ would round to one.
Ordinary autodiff can still lose small contributions when gradients cancel.
Build a policy with `spec.build(key, p=...)` or use `actor_file.snapshot.actor`
for inference with its saved $p$. Starting a new training run from actor weights
uses the new run's `--p`. Resuming a checkpoint requires a match.

The initialized `DiscretePolicy` is a JAX pytree. Its leaves are trainable arrays.
Register static metadata such as category offsets with JAX so it stays out of
the optimizer. `DiscretePolicy[Obs]` accepts an encoder with `encode(obs)` and
`embed_dim`. It concatenates the embedding and latent into a single query,
then calls `decoder.decode(query, p=self.p)`. The decoder exposes `input_dim`
and `num_actions`. The latent width is `decoder.input_dim - encoder.embed_dim`.

Each rollout carries its own latent pytree. Its structure, shapes and dtypes
must stay constant. Pass the policy explicitly to transformed functions so
actor refreshes supply the current weights.

```python
latent = policy.initial_latent(key)
step = jax.jit(type(policy).action_values)
values, next_latent = step(policy, observation, latent)
action = values.argmax()
```

Commit `next_latent` after the step. The collector resets each environment’s
state on termination or truncation. Both current policies carry a Gaussian
vector and the key for the next draw. The collector’s `--episode-latent`
option holds the initial state for the episode. For diagnostics, pinned
playback and training, `policy.values_at(obs, z)` evaluates a fixed vector
without advancing state. The loss shares one draw across a temporal window.

Actor files and learner checkpoints require matching model code and pytree
layouts. Files created with the former separate parameter tuples are incompatible.

Pass a standalone Python file with the model option.

    --initialization.model ./experiments/my_model.py

The file exports the same `make_policy(key, observation_space, num_actions, *, p)` factory.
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
uv run --extra human python -m scripts.play
```

Open [Player](http://localhost:8090/#player). The default source is the local
trainer. Use `--actor-path actor.npz` for a file or `--policy-url URL` for a
different trusted policy service. Include `--extra cuda` to make GPU inference
available. Choose a device in the dashboard or press <kbd>F3</kbd> to switch
without resetting the episode or latent. JAX compiles the first prediction
on each device. The browser never loads model code.

Each tab starts paused with its own Gymnasium environment, random streams,
policy, history and recorder. The browser saves preferences locally per player
address, environment and action/latent dimensions. New tabs inherit the last
saved preferences. Changing a setting only affects the current simulation.
Switching to Training or hiding the tab pauses playback. Enable **Pause on blur**
to pause even when a visible dashboard loses focus.

On WebSocket disconnect, Python finishes any current step, then stops stepping,
recording new transitions and polling for policies. Accepted recordings can
still drain. The same tab can reconnect or reload within five minutes to recover
the paused episode, including history and retained observations. The session
lives in memory and expires on server restart. If the network silently fails,
WebSocket heartbeats detect the loss. A fresh session always starts paused.

#### Playback and video

- <kbd>Space</kbd> toggles continuous play. Python advances the simulation at the
  chosen steps per second. <kbd>F4</kbd> toggles uncapped simulation. **Video FPS**
  separately limits how often Python renders for the WebRTC video track.
  Both rates default to the environment's render rate, or 30 when unspecified.
  Slow encoders can skip frames and the browser schedules presentation. The
  history and action values can run ahead of the video. Recording still uses
  the original observations from each selected step.
- Pausing returns an authoritative JPEG and state for the same completed step
  over the reliable WebSocket. While paused, tap <kbd>Enter</kbd> for one
  agent step or tap a bound key for one step with that action. Hold either
  until key repeat to keep stepping at the **Simulation** rate. An action
  key overrides the agent while held. Release it with <kbd>Enter</kbd> still
  down to resume agent steps. The browser draws each still before requesting
  another, so round trips limit the rate. Steps and history work without WebRTC.
- Drag **Simulation** to change the paced rate. Double-click or press
  <kbd>Home</kbd> on the dial to restore the environment default (gold triangle).
  The purple dot shows the rate implied by the last environment render alone,
  $1000 / \mathrm{renderMs}$. It excludes inference, encoding and transport.
- Double-click the policy refresh dial or press <kbd>Space</kbd> while it has
  focus to toggle timed refresh. The dimmed dial keeps its last interval.
  When enabled, the player checks for a policy even while paused. Drag the dial
  to adjust the interval or press <kbd>Home</kbd> to restore the one-second default.
  **On reset** and **By step** wait for a policy at reset and every $N$ completed
  steps respectively. The step count spans episodes. All three triggers work
  independently in Python. A decision and its bootstrap always use the same
  weights. Disable all three to refresh manually with the refresh button.

#### Controls and recording

- Turn off **Auto-reset** (the repeat icon) to keep the final frame and history after termination
  or truncation until you press **Reset**.
- The bar above the episode statistics shows progress toward the step limit.
  Edit the number after the slash under **Step** and press <kbd>Enter</kbd>.
  Clear it to restore the environment default. With no known limit, the bar
  stays hidden until you set one. The limit applies to this tab across resets.
  If the current step already meets the new limit, the next step truncates the
  episode. The environment can still end it earlier. Training and other tabs
  keep their own settings.
- Click a binding and press a new key, <kbd>Backspace</kbd> to unbind or
  <kbd>Esc</kbd> to cancel. Hold multiple keys together to bind a chord.
  The longest matching chord wins.
- **Record** defaults to **Off**. <kbd>F1</kbd> toggles recording all steps
  and <kbd>F2</kbd> toggles overrides. The recorder sends experience to the
  trainer at `--address`, independently of the policy URL and video link.
- Under **Latent z**, **Episode** (default) draws $z$ on reset and **Step**
  draws before each decision. Selecting a sampling mode draws immediately.
  **Constant** freezes the current vector.
  Each qbar maps a standard normal latent coordinate to its percentile.
  Dragging any coordinate pins the vector. The yellow robot marks the agent,
  the green person marks an override, and both turn green on agreement.
  Hover over a binding for Q and the gap $g=\max_a Q(s,a,z)-Q(s,a_t,z)$.
  Drag the action dial to rescale gaps, or focus it and use the arrow keys.
  The ring at the right marks zero gap. Each marker sits at $2^{-g/m}$, where
  $m$ is the gap halfway across the dial. The first frame with any separation
  initializes $m$ to the median positive gap.
- Double-click the action dial or press <kbd>Space</kbd> while it has focus
  to toggle **Live Q**. When enabled, it shows the next decision and evaluates
  human moves. Turning it off dims the dial and skips inference during overrides.
  Automated moves still need the actor.
  Missing evaluations leave gaps in the forecast. Reward and discount time continue.
- **Keep from reset** retains the next episode's observations in Python.
  Enable it in **Episode history** and press **Reset**. Pause at any time and
  choose **Re-evaluate** to batch the stored observations under
  the displayed policy and latent, including skipped overrides. **Back to live**
  restores the original estimates. This costs memory proportional to episode
  length and observation size. It is independent of sending experience to replay.

The line forecasts total discounted return. With $G_t$ the discounted rewards
earned before step $t$, each candle starts at $G_t + (1-p)^t Q(s_t,a_t)$ and
ends on the line at $G_{t+1} + (1-p)^{t+1}V(s_{t+1})$. The signed difference
is the discounted TD surprise. Both endpoints use the same policy and latent.
Termination sets the bootstrap to zero. Truncation keeps the actual successor.
Changes of evaluator and overrides can move the line independently of surprise.
Gold shading and an underline on the time axis mark consecutive overridden steps,
including actions taken with **Live Q** off.

Hover for the step, forecast and surprise. Drag horizontally to zoom and
double-click to reset. Chart.js draws the player history on an offscreen canvas
in a worker. When editing worker code during development, run `bun run worker`
in `dashboard/` to rebuild it. The dev and production scripts do this at startup.

#### Connecting remotely

The dashboard development server defaults to `127.0.0.1:8090`; override
its bind address and port with `ZOORKHANEH_DASHBOARD_HOST` and
`ZOORKHANEH_DASHBOARD_PORT`. The player defaults to `127.0.0.1:8082`
and accepts `--host`, `--port`, and an additional exact `--origin`.
Its `--address` is the experience **destination** (host:port), not the
player bind address; `--policy-url` selects the policy source.

For development on a trusted LAN or private overlay network, run the dashboard
and player on the trainer machine (replace the example address with its own):

```sh
# Dashboard, from dashboard/
ZOORKHANEH_DASHBOARD_HOST=0.0.0.0 bun run dev
# Player, from repository root
uv run --extra human python -m scripts.play --host 0.0.0.0 --origin http://192.168.1.10:8090
```

Open `http://192.168.1.10:8090/#player`. The browser defaults to the
dashboard's hostname for the player (8082), database (3000), and policy
download (10155), with schemes matching HTTP/HTTPS. Override their full URLs
using the `player`, `uri`, and `policy` query parameters; `database`
overrides the database name. The trainer already accepts `--experience-addr`,
`--policy-addr` and `--uri`. Expose the database and policy listener to
the browser only if it needs direct access; the experience listener can
remain loopback when player and trainer share a host.

For access outside a trusted private network, use an authenticated TLS
reverse proxy for the services and specify the corresponding URL overrides,
for example `https://dashboard.example.org/?player=wss://player.example.org/`.
Supply `--origin https://dashboard.example.org` to the player. The origin
check alone does not authenticate users; the development server and raw
experience/policy listeners are not designed for public exposure.

The WebSocket carries commands, history, stills and WebRTC signaling. Live
media uses a separate ICE path, so forwarding the WebSocket alone may leave
only stills available. By default the endpoints use local network candidates
without external discovery services. Set `ZOORKHANEH_ICE_SERVERS` on the Python
process to a JSON list of ICE servers for both endpoints, for example
`[{"urls":"stun:stun.example.org:3478"}]`. Use a reachable TURN relay when a
direct route is unavailable. The dashboard receives these settings, so use
short-lived relay credentials.

### Persistence

Policy downloads, actor files and checkpoints use the `zoorkhaneh/2` NPZ
format with `p`. The loader rejects earlier actor and checkpoint files.
Replay-only exports retain `zoorkhaneh/1` because they contain no discount.
A typed JSON header identifies the artifact, environment, observation tree,
model source, `p` and update count. Readers require the exact schema,
tree layout, array names, shapes and dtypes. Old formats 1–5 are rejected.
Keep the original runtime for older experiments or export a new policy from
a current trainer. Only load trusted files because model references identify
executable Python code.

The trainer can write two kinds of archive on an orderly <kbd>Ctrl</kbd>+<kbd>C</kbd>.
Add the following options before the initialization subcommand.

- `--checkpoint run.npz` saves the policy, optimizer moments, learner key,
  submitted update count, replay and its placement RNG together. The owner
  finishes the current dispatch and includes staged replay patches before
  atomically replacing the destination. Resume with
  `initialization:resume --initialization.path run.npz` and the same optimizer,
  learning rate, `p`, batch size, temporal size and capacity.
  The device and mutable replay setting may change. The database target
  remains an absolute update count.
- `--save-replay experience.npz` exports just the ring and placement RNG.
  Use `--load-replay experience.npz` with a fresh or weights-only initialization.
  Environment, spaces and capacity must match. A replay export can be used
  with a different model. Live TCP stream IDs and open heads are never restored.
  Unread network data is outside the checkpoint boundary. Replay that has never
  received an observation is saved without device-array payloads and remains
  unallocated after restoration.

Use `zoorkhaneh.checkpoint.save` and `save_replay` from the owner thread
for explicit snapshots during an embedded run. The HTTP policy endpoint
continues to serve inference weights only.

Each live experience stream owns a head and advances independently in one
flat ring. Rewards are stored directly on their outgoing edges, alongside
actions and topology; no cumulative reward reconstruction is needed.
A terminal edge can share its successor node with the reset
observation; a truncated episode keeps the real bootstrappable successor
followed by an unlink. --capacity means total ring capacity. Device storage is
allocated on the first observation, which is broadcast into unused cells;
actions, rewards and topology start at zero. The discrete loss averages over
valid sampled edges (zero loss for an empty finite batch), not all candidates.

## Tests

    uv run pytest -q

## Standalone engine

The Python engine can be constructed without creating an environment. It
owns exactly one policy, optimizer (and optimizer state), and replay runtime.
The trainer holds the model specification. Its state contains the initialized
policy, optimizer state and PRNG key.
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
A fresh `HeadReplay.empty(...)` has no device storage; its snapshot is `None`
until the first observation arrives.
HeadReplay maintains exact host-side valid-edge counts, avoiding a device
synchronization in the update loop. Only the Python scheduler owns mutable
trainer and replay state.

The engine imports no bundled algorithms or model factories. A custom algorithm
supplies a JAX pytree with a scalar `loss(self, batch, key)` method using the
shared temporal experience contract. Initialize it before constructing
`learner.State(policy, learner.init_optimizer(optimizer, policy), key)`.
The learner optimizes the full pytree by default. A policy with additional
state can return `(weights, bind)` from `partition()` so the learner can rebuild
the policy with new weights. This keeps the Bellman policy's replay out of
Optax. A policy can provide `sample_replay(memory, key, batch_size, temporal_size)`
for the default replay sampler and `after_update(batch)` to return a policy with
refreshed inference state. An explicit replay sampler takes precedence.
The native model loader checks the rollout interface. The player’s latent controls currently require Gaussian vectors.
The current learner remains scalar-loss/Optax based; algorithms requiring other
update semantics are not yet supported.

## Local SpacetimeDB control plane

See [rust/control/README.md](rust/control/README.md) for the database-controlled
runtime, which subscribes to an absolute training target and reports progress.
