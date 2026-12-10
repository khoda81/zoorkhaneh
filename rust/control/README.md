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

    cargo build --locked --manifest-path rust/control/Cargo.toml -p zoorkhaneh-control --release --target wasm32-unknown-unknown
    spacetime publish --server local --bin-path rust/control/target/wasm32-unknown-unknown/release/zoorkhaneh_control.wasm zoorkhaneh
    spacetime generate --lang rust --bin-path rust/control/target/wasm32-unknown-unknown/release/zoorkhaneh_control.wasm --out-dir rust/control/client/src/module_bindings

Building directly avoids incompatible compact imports emitted by newer wasm-opt versions.

The generated bindings are deliberately not hand-written. The control workspace
is separate temporarily so the existing locked standalone runtime is unaffected.
Both Cargo.lock files are committed. Use a matching initial actor and replay as in the standalone
example:

    uv run --extra cuda python -m scripts.run_rust --control http://127.0.0.1:3000 zoorkhaneh 128 --init-actor initial.npz --load-replay demo.npz --lane-capacity 65536 --batch-size 64 --temporal-size 8 --gamma 0.99 --lr 0.003 --optimizer adam --seed 42 --device gpu

From another terminal:

    spacetime call --server local zoorkhaneh set_target 10000
    spacetime sql --server local zoorkhaneh "SELECT * FROM trainer_status"
    spacetime call --server local zoorkhaneh set_target 20000
    spacetime call --server local zoorkhaneh set_target 0

Targets are absolute update counts within this process, not increments.
Setting zero pauses after already submitted chunks finish. A target below
completed updates never rolls back weights. The daemon stays alive at its target.
The client retains the last received target on disconnect, reconnects in its
own thread, then reconciles against the current database target. Routine console logging is disabled. Status is
coalesced and published at most once per second; reported_at indicates freshness.

To verify: start paused, set target 5 with chunk 2 and observe completed=5,
raise to 9, then set zero and confirm completion stops increasing. While a
long target is active, stop the database and verify that completed updates have advanced after reconnecting. Restart the database and verify status catches up.

This is not yet a persistent trainer identity: restarting the daemon resets
local update counters, while the database target survives. Reset target to zero
before starting a new process if needed. No live ingestion or snapshot commands
yet. Ctrl+C terminates the daemon without saving a snapshot.


## Replay head lifecycle

The native runtime now uses a flat four-array replay (observations, actions,
float32 cumulative rewards, outgoing edge bytes). Host-side HeadReplay owns
connection-local stream handles. A message carries an observation and an
optional incoming Transition(action, reward, is_terminal); None means unlink.
A terminal message can carry the reset observation, while a truncated episode
sends the final observation with a nonterminal transition, then an unlink.

On a new or displaced stream, allocate a uniformly random cell. Overwriting
a cell clears both adjacent edges and evicts any head at that position.
A displaced stream retains its current observation in host memory. Closing a
stream drops its head mapping without removing past experience. One batch
is planned in arrival order, then scattered as unique final writes.

Sampling is uniform over the whole capacity, including empty cells. Sparse
archive preloads can therefore have many masked candidates; benchmark before
adding an occupancy-aware sampler. The original CLI --lane-capacity currently
means total capacity in the native single-buffer path; the legacy Python
orchestrator still uses its old synchronized layout. No network ingestion yet.
