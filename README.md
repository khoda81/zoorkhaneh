# Zoorkhaneh

AIM control for discrete actions. Each update uses the same transition format for
self-play, human input and offline replay. The learner receives the observation,
action, reward, successor and terminal flag. It never receives an expert label.

## Run

Use Python 3.13 or 3.14 and uv. The in-process trainer and tests run on CPU.

```sh
uv sync
uv run pytest -q
```

For the asynchronous daemon, follow the [control plane setup](rust/control/README.md)
to build the Rust extension, generate bindings and start SpacetimeDB. Start the
trainer, a collector and a target in separate terminals.

```sh
uv run zoorkhaneh --capacity 16384 --batch-size 256 --p 0.01 --lr 0.003 \
  --optimizer adam --device cpu --checkpoint artifacts/run.npz \
  initialization:create-actor --initialization.env CartPole-v1 \
  --initialization.model zoorkhaneh.models.mlp
uv run python -m scripts.collect --envs 4
spacetime call --server local zoorkhaneh set_target 1000
```

The default experience and policy listeners are `127.0.0.1:64021` and
`http://127.0.0.1:10155/policy`. For CUDA, add `--extra cuda` to uv and
pass `--device gpu` to the trainer.

## From replay to action values

1. Rotate the replay ring and partition it into disjoint windows of length
   `--temporal-size` (default 1). Sample nonempty windows without replacement.
   Short windows, unlinks and missing slots contribute no evidence.
2. Encode both endpoints. Let $b_i$ be zero for terminal transitions and
   $1-p$ otherwise, with $0 < p \le 1$. The interval $[L,U]$ is the hull of
   zero and the sampled fixed points $r_i/(1-b_i)$. A time limit still bootstraps.
3. For each query, sum kernel weights and weighted targets by action. Split a
   unit of prior mass across all $A$ actions, so each gets $h=1/A$. The Bellman
   solve assigns that mass the empirical floor $L$. Solve the coupled equations

$$
y_i=r_i+b_i\max_a Q(s'_i,a),\qquad
Q(s,a)=\frac{hL+\sum_{i:a_i=a}w_i(s)y_i}{h+\sum_{i:a_i=a}w_i(s)}.
$$

The regret is $\max_b Q(s,b)-Q(s,a)$. It is a point estimate. The fixed-encoder
map contracts by at most $1-p$. Howard policy iteration solves the linear
system for the current policy and then improves it. The learner reports the
remaining normalized Bellman residual and the number of policy evaluations.

### Encoder objective

Each target becomes fractional evidence $(z_i, 1-z_i)$ in its action's two
outcome bins, with $z_i=(y_i-L)/(U-L)$ and zero for a zero-width interval.
Initialize all bins with equal mass $1/(2A)$ for prediction. Remove the query
edge from the key set and minimize its single joint negative log likelihood.
The targets are frozen for this gradient and use the whole context, so the
leave-one-out readout can still have indirect self-influence through the solve.
After each encoder step the learner refreshes both the keys and targets.

### Memory and exploration

The context size is `batch_size * temporal_size`. The cost of the dense
system is quadratic in context storage and cubic per direct solve. Start with
256 rows. Increasing ring capacity increases the pool of available transitions
without increasing the size of the solve. Published actors contain the current
encoder and solved evidence for the last sampled context. An actor can forget
rare events when that sample changes.

The player and collector both sample an independent uniform outcome for
each action's share of the prior and choose the largest sampled score.
Empty memory produces uniform actions. The Bellman solve, Q display and
regret calculation use the lower endpoint, so a sampled action can have
positive regret. Set `--episode-latent` on the Gym collector to hold the
same random draw for an episode.

## Model modules

A model module provides an encoder and an AIM policy factory. For example,

```python
from zoorkhaneh.algorithms.aim import AIMPolicy
from zoorkhaneh.models.mlp import make_encoder


def make_policy(key, observation_space, num_actions, *, p, context_size):
    return AIMPolicy.create(
        make_encoder(key, observation_space),
        num_actions,
        p=p,
        context_size=context_size,
        kernel="spherical",
    )
```

The stock MLP uses two residual blocks of width 32 and Gaussian affinities.
It accepts Box and Discrete observations and nested Dict or Tuple combinations.
The grayscale CNN uses spherical affinities. Both kernels have peak weight one.
Absolute kernel scale sets how strongly a query is pulled toward the floor.

Initialize each rollout with `latent = actor.initial_latent(key)`. Each step
calls `scores, latent = actor.action_values(obs, latent)` and takes
`scores.argmax()`. Use `values(obs)` and `regrets(obs)` for diagnostics.
An inference snapshot only supports the discount and
context size used to create its targets. Start from fresh weights or a replay
export to change these settings. Use a matching AIM checkout in every process.

Pass a standalone Python file with the model option.

    --initialization.model ./experiments/my_model.py

The file exports the same `make_policy(key, observation_space, num_actions, *, p, context_size)` factory.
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
without resetting the episode. JAX compiles the first prediction
on each device. The browser never loads model code.

Each tab starts paused with its own Gymnasium environment, random streams,
policy, history and recorder. The browser saves preferences locally per player
address, environment and the action count. New tabs inherit the last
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
- The yellow robot marks the agent's sampled action,
  the green person marks an override, and both turn green on agreement.
  Hover over a binding for Q and the regret $g=\max_a Q(s,a)-Q(s,a_t)$.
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
  the displayed policy, including skipped overrides. **Back to live**
  restores the original estimates. This costs memory proportional to episode
  length and observation size. It is independent of sending experience to replay.

The line forecasts total discounted return. With $G_t$ the discounted rewards
earned before step $t$, each candle starts at $G_t + (1-p)^t Q(s_t,a_t)$ and
ends on the line at $G_{t+1} + (1-p)^{t+1}V(s_{t+1})$. The signed difference
is the discounted TD surprise. Both endpoints use the same policy.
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
serves the encoder and its solved context.

Each live experience stream owns a head and advances independently in one
flat ring. Rewards are stored directly on their outgoing edges, alongside
actions and topology; no cumulative reward reconstruction is needed.
A terminal edge can share its successor node with the reset
observation; a truncated episode keeps the real bootstrappable successor
followed by an unlink. --capacity means total ring capacity. Device storage is
allocated on the first observation, which is broadcast into unused cells;
actions, rewards and topology start at zero. Only valid sampled edges contribute to the mean loss. Empty samples skip optimization.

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

Initialize with `learner.State(policy, learner.init_optimizer(optimizer, policy), key)`.
Only the encoder has optimizer state. A new solved context is published together
with the encoder that produced its keys. Actor serving never performs a solve.

## Local SpacetimeDB control plane

See [rust/control/README.md](rust/control/README.md) for the database-controlled
runtime, which subscribes to an absolute training target and reports progress.
