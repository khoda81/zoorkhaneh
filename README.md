# Zoorkhaneh — JAX async research runtime

First JAX-native implementation of current-state split anchored RMRL and
an independent asynchronous collector/learner. The old Torch implementation
is retained on the replay branch and in Git history, not carried as a
second backend.

## Run

    uv sync --extra cuda --extra lunar --extra wandb
    uv run --extra cuda --extra lunar --extra wandb pytest -q
    uv run --extra cuda --extra lunar --extra wandb zoorkhaneh --env LunarLander-v3 --envs 8 --gamma .99 --lr .003 --wandb

CPU-only: omit the cuda extra and set --device cpu. CartPole needs no lunar
extra. Python 3.13+. The CUDA 12 extra uses JAX's packaged CUDA libraries.
The old Torch lockfile is removed; generate the new uv.lock with uv sync.
For bounded continuous Box actions, e.g. Pendulum-v1, the actor is an
autoregressive piecewise-uniform density in normalized [-1,1] coordinates.
Default double sampling; --mode exact is discrete-only.

Use `--mode single --regret-gap linear` for the one-draw estimator of expected
regret, or `--mode single-exact --regret-gap linear` to enumerate discrete
actions. The default regret cost in those modes is squared regret. The
`double` and `exact` modes retain the square of expected regret.

The default hidden network is a two-layer SiLU MLP. Use `--architecture tanh`
for the original initialization and activations, or `--architecture resnet`
and `--architecture pre-ln-resnet` for constant-width residual networks. For
example, `--architecture pre-ln-resnet --hidden 256 256 256 256` uses one stem
and three residual branches. `--initializer legacy` pairs SiLU with the original
affine initialization. Continuous regret embeddings default to 64 features.
For an older continuous run that changed the final hidden width, pass that
width as `--feature-dim` to reproduce its embedding size.

## CarRacing CNN and live actor viewer

An opt-in discrete CarRacing adapter downsamples 96x96 RGB to 32x32
grayscale and flattens the result for the existing replay layout.
The cnn architecture uses three stride-2 convolutions (16, 32, 64
channels) followed by the configured SiLU dense layers. It currently
supports discrete actions only.

    uv run zoorkhaneh --env zoorkhaneh.envs:CarRacingCNN-v3 --architecture cnn --hidden 256 256 --capacity 65536 --batch-size 64 --steps 1000000 --critic direct --mode exact --eval-episodes 0 --actor-path actor.npz

In a second terminal:

    uv run python -m zoorkhaneh.view --actor-path actor.npz

Use --sample for stochastic actions instead of greedy actions. The
viewer runs in a separate CPU-only process and refreshes the latest
complete actor snapshot without adding experiences to replay. Online
training publishes to the file at the normal actor publication cadence
and on normal completion. Snapshots are actor-only, not resumable
learner checkpoints. Closing or stopping the viewer does not stop training.

## Checkpoints and warm starts

Save the complete learner and replay ring with:

    uv run zoorkhaneh --env CartPole-v1 --checkpoint-path run.ckpt --checkpoint-every 10000 --steps 100000

Resume with the original configuration automatically loaded:

    uv run zoorkhaneh --resume run.ckpt --steps 200000

`--steps` is the **total** environment step target, not an additional
budget. For frozen replay, use `--offline-updates` as the total update
target. Checkpoints include all network parameters, optimizer state,
learner PRNG, ring payload and topology, counters and configuration.
Periodic checkpoints use accepted environment steps (or completed
updates offline); zero disables periodic writes but not the final
checkpoint. Normal completion always writes the latest checkpoint.
The file is an uncompressed, versioned NPZ regardless of extension,
written to a temporary file and atomically replaced. A crash or Ctrl+C
leaves the last completed checkpoint; it does not force a new one.
For online resumption, simulator state, collector RNG and outstanding
experience chunks are not saved. Each lane begins a fresh episode at a
new unlinked reset node; a small number of old edges may be evicted to
make room. Frozen replay preserves all ring contents and learner RNG.
A new W&B run is created by default, with cumulative training axes.

To reuse an existing actor-only snapshot in a fresh run, pass
`--init-actor actor.npz` along with the matching environment and model
settings. Optimizer, replay and counters start fresh. In latent Q mode
the actor snapshot contains the entire latent Q network.

`--resume` defaults to writing back to the same checkpoint; use
`--checkpoint-path other.ckpt` to preserve the original. Model, objective,
optimizer and replay shape settings must match. Runtime settings such as
device, replay backend, batch size and update chunk may change.
Use a checkpoint and actor path on the same local filesystem as their
temporary files, with enough space for two checkpoint copies.

## CUDA scheduling

The training CLI enables XLA CUDA graph while-loop capture on Linux NVIDIA
systems (detected via /dev/nvidiactl), unless XLA_FLAGS already explicitly
sets xla_gpu_enable_command_buffer. The default update chunk is 128.
To disable while capture or restore the original chunk size for profiling:

    XLA_FLAGS="--xla_gpu_enable_command_buffer=-WHILE" uv run zoorkhaneh --update-chunk 16

On other platforms, or when calling train() directly from Python, set
XLA_FLAGS before importing JAX if appropriate. XLA checks CUDA support
before capturing conditional nodes. Mutable replay remains opt-in via
--mutable-replay so the donated-array implementation is an A/B baseline.

## Architecture

A collector thread owns independent CPU environments, batches CPU actor
inference and emits owned, time-major experience chunks into a bounded queue.
The learner owns the accelerator replay and parameters, inserts chunks,
and repeatedly runs a JIT-compiled scan of sampling and optimizer steps.
No fixed update-to-data ratio. A readiness check at each update chunk
bounds outstanding work and lets insertion, publication and logging
make progress. The collector can continue on an older immutable actor.
When a publication is due, the learner initiates async host copies;
a publisher thread converts the completed snapshot to CPU device arrays.
The mailbox only retains the latest snapshot. No critic is sent to collectors.
No explicit pinned-memory or separate transfer-stream guarantee in v1;
JAX controls transfers. Actual overlap is a profiling question.

Environment steps, learner updates and elapsed wall time are separate
counters. Queue backpressure bounds host memory. The learner keeps at most
two scans in flight, waiting for the older one after submitting the next.
Training metrics and actor publication use completed scans; shutdown drains
the outstanding scan. Collection stops at the
requested steps rounded up to a multiple of envs; accepted chunks are
drained before stopping. Evaluation uses independent CPU environments and
published actor versions, with a final evaluation of the latest actor.
Evaluation and publication run in separate executor slots. --eval-episodes
0 disables evaluation. Optional W&B logs training losses, gradient norms,
throughput, version counters, episode returns and evaluation scores.

## Human demonstrations and replay archives

    uv sync --extra cuda --extra lunar --extra wandb --extra human
    uv run --no-sync -m zoorkhaneh.record --env MountainCar-v0 --output demo.npz
    uv run --no-sync zoorkhaneh --env MountainCar-v0 --mode single --load-replay demo.npz

Use A/D to move, and W for the lander's main engine. Close the window to
save all recorded transitions, including unsuccessful and partial episodes.
Built-in controls cover CartPole, MountainCar (both), Acrobot, Pendulum and
LunarLander (both); other environments can provide native-action key mappings
with `--keys` and `--noop` (JSON). `--fps` can slow down gameplay.

`--load-replay` is repeatable; `--save-replay path.npz` exports the final
buffer. The compressed, versioned NPZ contains the environment ID, observations,
normalized actions, rewards, bootstrap masks and actual next observations.
It is portable across devices, lane counts and capacities, provided the new
ring has room for every imported edge, its endpoints and fresh live heads.
The existing cumulative-reward float32 rounding still applies. Truncation
bootstraps; original episode-boundary metadata is not a replay field.
Loaded transitions count toward learner warmup, not the online environment
step budget or collector warmup. Demonstrations are ordinary replay and can
be overwritten. Archives are not model/optimizer/RNG checkpoints.

## Frozen replay training

    uv run --no-sync zoorkhaneh --env MountainCar-v0 --mode single --load-replay demo.npz --offline-updates 100000 --capacity 4096 --batch-size 256 --update-chunk 64 --wandb

`--offline-updates N` requires a nonempty replay archive and disables the
collector entirely. Replay is fixed, sampled with replacement; online warmup
and the environment step budget do not apply. The final scan is shortened
if needed to stop at exactly N optimizer updates. `--eval-every` now counts
completed optimizer updates, not environment steps. Evaluation still runs on
independent environments and does not insert transitions. The progress bar
and W&B training/evaluation axes count updates; online environment steps stay
zero. The same learner, objective, optimizer, replay and evaluator are used
in both modes. Full learner checkpoints are available via --checkpoint-path and --resume.

## Replay representation

Three payload arrays: obs, act, cumulative reward. One uint8 edge array:
0 unlinked, 2 terminal, 3 linked with bootstrap. Low bit controls
bootstrapping, second bit controls sampling. Truncations use 3 and then a
separate reset node, just like terminal transitions except for bootstrap.
The arrays are shaped (capacity/envs, envs, ...). Capacity counts nodes,
not transitions, and must be divisible by the number of lanes with at
least three nodes per lane. Per-lane head, scalar extent and sampleable
count are device scalars/arrays, not per-transition index arrays.

Insertion writes the action to the source, the next observation and
cumulative reward to the destination, and optionally a reset node with
zero reward. Overwrite invalidates the outgoing edge of an evicted node.
The real terminal observation is never replaced with an auto-reset
observation. Immediate reward is the difference of adjacent cumulative
rewards. Float32 cumulative cancellation is possible in long episodes.

Sampling is uniform with replacement by fixed-shape rejection of
unlinked candidates on-device. No dynamic-size nonzero, sorting, CPU
index or duplicated successor observation. Empty replay is a precondition
violation; the runtime waits for warmup before dispatch. Low occupancy
and very uneven lane progression can reduce rejection efficiency.
append_many donates the replay buffers; the learner has exclusive
ownership of the returned handle. No explicit frontier is needed:
JAX dependencies order transfers, insertion and sampling.

## Algorithm

Q(s,a)=V(s)-D(s,a), with a zero-regret anchor. For continuous actions
D=||h(s,a)-h(s,mu(s))||². For discrete actions D_a=(h_a-min_b h_b)².

e = r + gamma * bootstrap * V(s_next) - V(s) + D(s,a)
L = e² + E_pi(s)[D(s,b)]²

In double mode two independent current-state actions estimate the
squared expectation via D1*D2. A unit-valued score multiplier supplies
the joint score gradient; both regrets and both value evaluations
differentiate. No target networks, gradient clipping or actor weighting.
Terminal and gamma=0 transitions still train the actor.

Use `--detach-value` for a semi-gradient ablation: stop the successor
value derivative only, preserving the forward loss and all other gradients.
Full gradients remain the default. Collection and evaluation log raw
termination and truncation counts separately (both flags may be true).
`train/terminal_fraction` is the fraction of sampled replay transitions
with bootstrap disabled, averaged over the reported learner scan.

## Tests and microbenchmarks

    uv run pytest -q
    uv run --extra cuda python -m benchmarks.replay --device gpu

The benchmark times warmed-up insertion, sampling and fused updates
separately. It is not an end-to-end rollout/learning overlap benchmark.
CPU smoke test covers the threaded scheduler. This first version does
not port TD3/DQN, support GPU simulators, multiprocessing environment
lanes, CPU-backed replay or raw gradient snapshots.
No finite-step neural AROSE or variable-replay stability claim is made.


## Gaussian latent Q (discrete actions)

A single Q network takes a standard-normal latent z in addition to the
observation. CNNs concatenate z after convolution, before the dense
layers. Each replay transition samples one z and uses it for both
endpoints. The objective is simply the mean squared Bellman residual:

    e = r + gamma * bootstrap * max_a Q(s_next, a, z) - Q(s, a, z)
    L = mean(e**2)

Full gradients by default. No separate actor, temperature, mixture
weights, or target network. Collection samples z per decision and
executes argmax_a Q(s,a,z). Greedy evaluation uses argmax of a fixed
16-sample approximation of mean Q (normal midpoint quantiles for scalar
z); --sample in the live viewer uses fresh random latents. Random
warmup and optional epsilon exploration are unchanged.

    uv run --extra cuda --extra lunar --extra wandb zoorkhaneh --env zoorkhaneh.envs:CarRacingCNN-v3 --architecture cnn --hidden 256 256 --capacity 65536 --batch-size 64 --steps 1000000 --critic latent --epsilon 0 --eval-episodes 0 --actor-path latent-actor.npz --wandb

    uv run --extra lunar python -m zoorkhaneh.view --actor-path latent-actor.npz --sample

The default is a scalar z. Use --latent-dim 0 for ordinary direct
residual Q learning without stochasticity (the rest of the architecture
and objective are unchanged), or choose a wider latent. The existing
actor publication slot carries the Q network in this mode. RMRL's
actor-gap mode does not apply. This is not Bayesian conditioning, and
the network may learn to ignore z. No neural ROSE guarantee is claimed.

For a viewer-only exploration ablation, use `--latent-per-episode` instead
of `--sample`. It draws one Gaussian latent at reset and holds it until
termination or truncation. The flag implies sampled behavior and requires
a latent Q snapshot. Live weight refreshes continue as usual; to compare
fixed policies, use a copy of the snapshot that is no longer being written.
Training and the collector are unchanged.
