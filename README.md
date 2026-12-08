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
Default double sampling (historical comparison); use --mode single for
the one-sample objective. Both exact modes are discrete-only.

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
counters. Queue backpressure bounds host memory. Collection stops at the
requested steps rounded up to a multiple of envs; accepted chunks are
drained before stopping. Evaluation uses independent CPU environments and
published actor versions, with a final evaluation of the latest actor.
Evaluation and publication run in separate executor slots. --eval-episodes
0 disables evaluation. Optional W&B logs training losses, gradient norms,
throughput, version counters, episode returns and evaluation scores.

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
Two distinct objectives, with sampled and exact estimators:

| Mode | Per-transition objective | Actor samples |
| --- | --- | --- |
| double (default) | e² + (E_pi D)² | 2 |
| exact | e² + (E_pi D)² | 0 (discrete) |
| single | e² + E_pi[D²] | 1 |
| single-exact | e² + E_pi[D²] | 0 (discrete) |

Double uses independent D1*D2; single uses D². Both use a unit-valued
score multiplier with stopped log probability in the subtractive term,
so the expected first derivative includes the score and regret gradients.
Sampled actions are held fixed; the critic, anchor and both value
evaluations remain differentiable. Single is a different objective:
it adds Var_pi(D) to double, not a lower-cost unbiased estimator of
the original gradient. No target networks, gradient clipping or actor
weighting. Terminal and gamma=0 transitions still train the actor.

    uv run --no-sync zoorkhaneh --env Pendulum-v1 --mode single --steps 100000
    uv run --no-sync zoorkhaneh --env CartPole-v1 --mode single-exact --steps 100000
    uv run --no-sync python -m benchmarks.replay --device gpu --mode single

Add --detach-regret to any mode to remove only the gradient from the
policy gap into the critic. The Bellman residual is still differentiated
through both value evaluations, the replayed action regret, and its
anchor. Forward loss values and the actor's first derivative are unchanged
at matched parameters and sampled actions. Coupling remains enabled by
default. The detached update is a triangular actor/critic field rather
than the full gradient of the displayed scalar loss.

    uv run --no-sync zoorkhaneh --env Pendulum-v1 --mode single --detach-regret --steps 100000
    uv run --no-sync python -m benchmarks.replay --device gpu --mode single --detach-regret

Tabular stability arguments require independent directly optimized Q and
simplex policies, deterministic transitions and discount < 1. They do
not establish neural, finite-step, or Adam stability.

## Tests and microbenchmarks

    uv run pytest -q
    uv run --extra cuda python -m benchmarks.replay --device gpu

The benchmark times warmed-up insertion, sampling and fused updates
separately. It is not an end-to-end rollout/learning overlap benchmark.
CPU smoke test covers the threaded scheduler. This first version does
not port TD3/DQN, support GPU simulators, multiprocessing environment
lanes, CPU-backed replay, checkpoints/resume, or raw gradient snapshots.
No finite-step neural AROSE or variable-replay stability claim is made.
