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
in both modes. Model checkpointing and interprocess communication remain
future work.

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
lanes, CPU-backed replay, checkpoints/resume, or raw gradient snapshots.
No finite-step neural AROSE or variable-replay stability claim is made.


## Latent Q residual / joint evidence experiment

Discrete actions only. The shared CNN or MLP emits K Q-functions (one
categorical latent world per head). No separate actor or target network.
The existing replay, asynchronous collector, W&B, and actor snapshot viewer
are reused; for this mode the published "actor" payload is the critic and
global mixture weights. Sampled behavior draws a head and takes its argmax
independently at each decision; greedy evaluation/viewing instead uses
argmax of the mixture's expected Q. Use epsilon=0 after random warmup to
observe the induced stochastic policy without extra exploration.

    uv run --extra cuda --extra lunar --extra wandb zoorkhaneh --env zoorkhaneh.envs:CarRacingCNN-v3 --architecture cnn --hidden 256 256 --capacity 65536 --batch-size 64 --steps 1000000 --critic latent --hypotheses 8 --latent-loss evidence --evidence-beta 1 --epsilon 0 --eval-episodes 0 --actor-path latent-actor.npz --wandb

    uv run --extra lunar python -m zoorkhaneh.view --actor-path latent-actor.npz --sample

Each head uses its own successor maximum and the same head on all sampled
transitions. Terminal transitions do not bootstrap. Both ends are
differentiated by default; --detach-value remains an optional control.

For residuals e[b,z], evidence minimizes
-logsumexp(log_softmax(global_logits)[z] - beta * sum_b e[b,z]^2)
divided by beta * batch_size. Mixture logits are trained jointly with the
Q-functions. This fits a joint minibatch evidence mixture; it is **not**
exact posterior conditioning over fixed hypotheses, and repeated replay
does not represent independent new observations. Heads may collapse.
Beta has units of inverse squared reward; its default 1 is an experimental
choice, not a scale-invariant guarantee. RMRL's actor-gap modes and policy
parameters do not govern latent Q. --latent-loss residual instead trains
the uniform expected squared residual and samples uniform heads;
--hypotheses 1 gives ordinary direct residual Q-learning in either mode.
The log includes prior and batch responsibility effective head counts,
head Q disagreement, actor entropy, uniform and weighted Bellman loss.
No neural ROSE guarantee is claimed.
