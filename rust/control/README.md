# Local control plane

One daemon per database, initially paused until a subscription delivers a target.
This is a trusted local prototype: public read access and public reducers, no
authorization yet. Bind the server to loopback; do not expose it to other users.

Use SpacetimeDB CLI/server version **2.17.0**, matching the pinned Rust crates.
Install the CLI from https://spacetimedb.com/docs/getting-started/ and select
that version:

    spacetime version install 2.17.0
    spacetime version use 2.17.0

Run the server in a separate terminal:

    spacetime start --listen-addr 127.0.0.1:3000

From the repository root:

    uv run --no-sync python -m scripts.control_bindings
    spacetime publish --server local --bin-path rust/control/target/wasm32-unknown-unknown/release/zoorkhaneh_control.wasm zoorkhaneh

Install the Rust wasm32 target first (`rustup target add wasm32-unknown-unknown`).
The bindings helper builds the module directly to avoid incompatible compact
imports emitted by newer wasm-opt versions, then generates Rust and TypeScript
bindings from the same binary. Build the Python extension explicitly before
launching (this also regenerates bindings):

    uv run --no-sync python -m scripts.build_native

Rebuild after changing Rust or the schema. Training and --help never invoke
Cargo. Publication remains explicit; launching the trainer does not modify
the remote schema.

The generated bindings are deliberately not hand-written. The Python daemon
imports the native extension from the Cargo target directory. Both Cargo.lock
files are committed. To start from an existing actor with empty replay:

    uv run --extra cuda zoorkhaneh --update-chunk 128 --capacity 65536 --batch-size 64 --temporal-size 8 --gamma 0.99 --lr 0.003 --optimizer adam --seed 42 --device gpu initialization:load-actor --initialization.path initial.npz

Tyro parses one unified configuration, including daemon and trainer options:

    uv run --extra cuda zoorkhaneh --help

The database URI and name default to http://127.0.0.1:3000 and zoorkhaneh.
Override them with --uri and --database. The listener addresses can be supplied
with --experience-addr and --policy-addr, or via the existing environment
variables. --update-chunk defaults to 1.

From another terminal:

    spacetime call --server local zoorkhaneh set_target 10000
    spacetime sql --server local zoorkhaneh "SELECT * FROM trainer_state"
    spacetime sql --server local zoorkhaneh "SELECT * FROM trainer_telemetry"
    spacetime call --server local zoorkhaneh set_target 20000
    spacetime call --server local zoorkhaneh set_target 0

Targets are absolute update counts within this process, not increments.
Setting zero pauses after already submitted chunks finish. A target below
completed updates never rolls back weights. The daemon stays alive at its target.
The client retains the last received target on disconnect, reconnects in its
own thread, then reconciles against the current database target. Routine console logging is disabled. Changed status is coalesced in the control thread and published without a one-second throttle; reported_at is the database timestamp.

The control plane separates `trainer_config` (desired target), `trainer_state`
(applied target, learning rate, discount, batch and temporal sizes, optimizer,
scan size and replay capacity), and `trainer_telemetry` (latest counters and loss).
Applied settings are reported on change, not appended to telemetry. Only the target
has a controller-facing setter. Reporting reducers remain trusted-local, not
access-controlled. The telemetry table is still a replaceable snapshot; event
streaming and asynchronous raw tensor delivery are separate future changes.

This schema replaces `trainer_status`. For an existing prototype database, publish
to a fresh database name and regenerate both clients' bindings; the new database
starts with target zero. The old database need not be deleted.

To verify: start paused, set target 5 with chunk 2 and observe completed=5,
raise to 9, then set zero and confirm completion stops increasing. While a
long target is active, stop the database and verify that completed updates have advanced after reconnecting. Restart the database and verify status catches up.

This is not yet a persistent trainer identity: restarting the daemon resets
local update counters, while the database target survives. Reset target to zero
before starting a new process if needed. Policy downloads are available; policy upload and optimizer-inclusive snapshots are not yet implemented. Ctrl+C interrupts the Python owner and exits without saving a snapshot.
A blocking JAX operation or an in-progress worker transfer may delay shutdown.

## Scheduling and workers

The learner is the only owner of the Trainer and HeadReplay. It submits a
second scan before waiting for the oldest scan, so submitted updates are
derived from completed updates and the outstanding scan. A target reduction
never cancels submitted work. When idle, it blocks on a native wakeup socket
notified by accepted experience and changed control targets. Staged uploads
are flushed when there is no learning work to overlap.

The policy worker receives HTTP requests directly from the native I/O queue.
It takes the latest immutable completed parameter snapshot, initiates host
copies, serializes it and caches the native response bytes by version. A
separate latest-value telemetry worker extracts the completed scan's loss
and sends the counter/timestamp snapshot to Rust. The learner never waits
for either consumer. Transfers still compete for GPU/host resources; physical
overlap and throughput must be measured. Native TCP/HTTP listeners close on
shutdown, and the control thread observes a stop flag. The SDK's existing
25 ms network frame loop is retained; the learner has no timed idle polling.


## Replay head lifecycle

The native runtime now uses a flat four-array replay (observations, actions,
float32 immediate outgoing rewards, outgoing edge bytes). Host-side HeadReplay uses connection-local IDs directly from the transport. A message carries an observation and an
optional incoming Transition(action, reward, is_terminal); None means unlink.
A terminal message can carry the reset observation, while a truncated episode
sends the final observation with a nonterminal transition, then an unlink.

A head is created only on the first observation. All live heads have an
observation and a position. Allocate uniformly among
non-head cells; if a writer advances onto another head, immediately relocate
that head to a free cell. Overwriting clears both adjacent edges and
their action and reward payloads. Closing a stream drops its head mapping without removing
past experience. Close events and messages are applied in queue order, then
scattered as unique final writes. Replay trusts the transport's validated
input contract; malformed direct calls are not transactional.

The replay owner prepares patches in arrival order and uploads them into a
bounded two-slot staging queue. A scan only uses patches whose uploads were
ready when the owner committed them. Subsequent scans can continue on the
previous replay while uploads are outstanding. Staging preserves FIFO order
and applies backpressure to the ingress channel when both slots are occupied.
The reported replay size counts committed edges, not staged changes. JAX
still manages dependencies between device-local scatter writes and scans.

Sampling is uniform over the whole capacity, including empty cells. Sparse
replay can therefore have many masked candidates; benchmark before adding an
occupancy-aware sampler. --capacity means total capacity. Replay is populated
only through live ingestion; saving and loading are deferred.


## TCP experience ingestion (v2)

The daemon listens on 127.0.0.1:8081 by default. Override with
ZOORKHANEH_EXPERIENCE_ADDR if needed. This is a trusted local prototype:
no authentication or TLS. No SpacetimeDB schema changes are required.

The daemon starts with empty replay. Supply exactly
one initialization subcommand after the shared options:

    initialization:load-actor --initialization.path actor.npz
    initialization:create-actor --initialization.env CartPole-v1 --initialization.model zoorkhaneh.models.mlp

Loading requires an existing trusted snapshot. Creation initializes in memory,
using Gymnasium only to obtain observation and action space metadata. No
snapshot is written automatically. The environment identifier is retained for
experience compatibility checks, not used by the policy computation.
Training waits for valid experience even if the target is positive.
Set a training target as usual. Inspect trainer_telemetry.replay_size
to observe ingestion. Successful sending is not a commit acknowledgement.

For human play, use the same experience address and discrete-action environment
as the running trainer.

    uv run --extra cuda --extra human python -m scripts.play --recording overrides --fps 30

Each TCP connection is one logical stream. The trainer sends this schema
once on connection, in order (all integers little-endian):

    magic: b"ZKEX\x02" (5 bytes)
    layout byte length: u32
    observation layout: recursive binary tree (see below)
    discrete action count: u32

Layout node tags:

    Box:   u8 0, dtype u8, rank u8, rank * u32 dimensions
    Dict:  u8 1, child count u16, (key byte length u16, UTF-8 key, child)*
    Tuple: u8 2, child count u16, child*

Dict keys are sorted lexicographically; Tuple children retain position.
Dtype codes 0 through 11 are bool, uint8, int8, uint16, int16, uint32,
int32, float16, float32, float64, uint64, int64. The JAX runtime must support
all requested dtypes. The client compares the complete layout and action count,
then sends one byte 1 to accept (otherwise closes). No environment identifier
is sent. Every message contains the following fixed-width payload, with no
per-leaf headers or padding:

    observation: concatenated C-order little-endian leaves
    edge: u8 (0 = unlink, 2 = terminal, 3 = bootstrappable)
    if edge != 0: action i32, immediate reward f32

The first message must be unlink. Terminal observations can be the reset
observation; a truncation is a bootstrappable message followed by unlink.
A disconnect ends the chain, including on malformed or partial messages.
No client-specified tensor sizes or executable serialization are accepted.
The experience listener admits up to `replay capacity - 1` concurrent connections.
Each collector environment and each connected player reserves one slot.
Replay needs one spare cell to relocate a displaced head. Each connection
uses a worker thread and socket descriptors, so host resources can limit
concurrency earlier. Observations are limited to 1 MiB and queued payloads
to approximately 8 MiB (at most 256 events). The trainer coalesces up to
256 events at a scheduling boundary. TCP backpressure applies when full.
The server does not acknowledge individual writes; connection closure is
not proof that every accepted message has been processed.

Future transports can carry the same node/edge representation. No shared memory transport implemented yet.


## Independent online collection

Start the daemon with empty replay and a fresh policy (or load an existing
snapshot). For example:

    uv run --extra cuda zoorkhaneh --update-chunk 128 --capacity 65536 --batch-size 64 --temporal-size 8 --gamma 0.99 --lr 0.003 --optimizer adam --seed 42 --device gpu initialization:create-actor --initialization.env CartPole-v1 --initialization.model zoorkhaneh.models.mlp

In separate terminals:

    uv run python -m scripts.collect --envs 8 --steps 100000 --seed 43
    spacetime call --server local zoorkhaneh set_target 1000000

For LunarLander install the lunar extra in both environments; on a single uv
checkout use --extra cuda --extra lunar for both commands to keep dependency
sync consistent. Collector inference remains CPU-only.

The collector obtains environment and model metadata from GET /policy
(default http://127.0.0.1:8080/policy, override server bind with
ZOORKHANEH_POLICY_ADDR). It refreshes weights at collection boundaries,
batches inference across its environments, and opens one TCP experience
connection per environment. It exits on connection or download errors;
there is no automatic reconnect. Omit --steps for continuous collection.
The trainer does not depend on the collector remaining connected.

    curl http://127.0.0.1:8080/policy -o actor.npz

Watch the current live policy directly (refreshes once per second):

    uv run --extra cuda --extra human python -m scripts.play --latent-mode step

Use --actor-path actor.npz to watch a local snapshot instead, or --policy-url
for a nondefault trainer. The default is `--latent-mode episode`.
See [player controls](../../README.md#interactive-player-and-persistence) for
constant latents, the action return plot and the optional `--gamma` readout.

The player replaces view.py and record.py. It requires a policy (live or local),
a zero-based discrete action space, Box or nested Dict/Tuple observations with
Box leaves, and rgb_array rendering.
Default action bindings are available for the bundled classic-control,
LunarLander and CarRacing environments. Override them with, for example,
`--keys '{"a": 1, "d": 2, "w": 3, "s": 4}'` (native integer actions).
Chord names can be separated by `+`. Reserved keys are Space (pause), Enter
(step/hold while paused), F1 (record all), F2 (record overrides), F3
(cycle inference device), F4 (turbo), and Esc (quit). Manual keys step once per
press while paused, and override continuously while Enter is held. Turbo
removes the frame cap during simulation steps; the software display requests
no vsync in either mode. The HUD displays measured FPS. Paused idle frames
remain capped. Recording mode starts off unless explicitly selected with
--recording. --paused starts the simulation paused. --device gpu selects a
GPU at startup; GPU use requires the CUDA extra and an available device.
Device switching preserves the current episode, parameters and PRNG state.
The first inference on a new device can compile and briefly stall the window.

Policy downloads and experience streaming are independent background workers.
The HUD shows the active policy version, device, last action source, reward,
return, recording state and dropped step count. The bounded recording queue
never blocks the simulation; overflow or network failure can discard steps.
After any skipped/dropped step, reset or reconnect, the worker sends a fresh
Unlink observation before the next recorded transition. Pausing simulation or
toggling recording without stepping does not break linkage. Pending accepted
steps may still drain after recording is switched off.

Both collectors and player accept `--env` to override the actor environment.
Different IDs warn; incompatible observation/action spaces are rejected.
Experience protocol v2 requires rebuilding the native extension and restarting
producers. It does not change the SpacetimeDB module schema.


The HTTP response is an existing inference NPZ snapshot, encoded in memory.
Only download from a trusted trainer: snapshot metadata names executable
model modules. GET requests are bounded and coalesced, and the same update
version reuses cached serialized bytes. The dedicated policy worker handles
host transfer and serialization outside the learning loop. The endpoint is a
minimal local HTTP/1.x GET service, not a general-purpose or authenticated
HTTP server. No database migration is required. Full checkpoint/resume,
evaluation and logging orchestration remain unimplemented.


## Live dashboard

The dashboard is a Bun/TypeScript browser application. No Python
dashboard process, HTTP telemetry proxy, polling, or policy evaluation.
The browser subscribes directly to the public trainer_telemetry, trainer_state and trainer_config tables over
SpacetimeDB's WebSocket SDK. Generate bindings using the module built above:

    cd dashboard
    bun install
    bun run dev

Open http://localhost:8090. The optional query parameters uri and database
select the SpacetimeDB server and database (defaults: ws://127.0.0.1:3000,
zoorkhaneh). Set remaining updates relative to the latest reported completed
count or pause via the existing set_target reducer. Already submitted chunks
are never canceled; a concurrent advance may reduce the actual remaining work.
The policy download links directly to the trainer /policy endpoint (override
with the policy query parameter). Optimizer-inclusive snapshots are not yet
supported by the trainer. The development server serves frontend assets only. For static
hosting, run bun run build and serve dashboard/dist. No trainer credential
is embedded in the frontend. The database is a trusted local prototype.

The header shows database report interval, WebSocket arrival interval, chart
redraw interval and render duration separately. Counters update immediately
on received reports, independently of chart rendering. If report intervals
are still around one second, restart the daemon with the current source
(rebuild the native extension after Rust changes); an optimizer chunk may also take that long.
After schema changes, rebuild the native extension and republish the module (to a fresh database if needed).

History lives in the browser (last 3600 reports); a decreasing completed
counter clears it. Rates use the trainer's monotonic elapsed time sampled alongside completed
update counts, not database or browser arrival times. Coalesced reports
measure the total completed updates divided by the actual elapsed interval.
This measures host-observed wall throughput, including scheduling delays and
pauses, rather than individual GPU kernel execution time. Database timestamps
remain available for transport diagnostics. The telemetry schema includes a
new trainer_elapsed_micros field; republish the module before using the updated
clients. The control client coalesces intermediate reports on its
existing frame loop; this is not a durable event log. Plotly.js is loaded
from the pinned CDN bundle. Evaluation is intentionally omitted for now.

    bun test
    bun run check
