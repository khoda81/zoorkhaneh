"""Asynchronous CPU collection and device-resident split RMRL learning."""

import argparse
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from queue import Empty, Queue, SimpleQueue
from threading import Event
from time import monotonic
from typing import TypedDict

import gymnasium as gym
import jax
import numpy as np
import optax

from . import collector, learner, networks, replay, replay_io, rmrl, simplex
from .dispatch import ScanPipeline
from .progress import LogRecord, TrainingProgress


def train(
    args: argparse.Namespace,
    log: Callable[[LogRecord], None] = print,
    *,
    progress_update: Callable[[int], None] | None = None,
) -> LogRecord:
    offline_updates: int | None = args.offline_updates
    offline = offline_updates is not None
    if offline_updates is not None and (offline_updates < 1 or not args.load_replay):
        raise ValueError(
            "offline training requires a positive update budget and --load-replay"
        )
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]
    envs: list[gym.Env] = []
    stop = Event()
    incoming: Queue[collector.ExperienceChunk] = Queue(maxsize=2)
    events: SimpleQueue[collector.EpisodeEnd] = SimpleQueue()
    # Collection, publication and evaluation each need an independent slot.
    workers = ThreadPoolExecutor(max_workers=3)
    try:
        for _ in range(1 if offline else args.envs):
            envs.append(gym.make(args.env))
        space = envs[0].observation_space
        if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1:
            raise ValueError("v1 supports flat Box observations")
        actions = collector.ActionSpace(envs[0].action_space)
        if args.mode in ("exact", "single-exact") and not actions.discrete:
            raise ValueError("exact modes only support discrete actions")
        if args.regret_gap == "linear" and args.mode not in ("single", "single-exact"):
            raise ValueError("linear regret requires single or single-exact mode")
        if args.policy != "softmax" and (
            not actions.discrete
            or args.mode != "single-exact"
            or args.regret_gap != "squared"
            or args.detach_value
        ):
            raise ValueError(
                "simplex policies require discrete single-exact, squared regret and full gradients"
            )
        if offline:
            # Unlinked live heads are unused in frozen replay. No rollouts or resets.
            initial = np.zeros((args.envs, *space.shape), np.float32)
        else:
            initial = np.stack(
                [env.reset(seed=args.seed + i)[0] for i, env in enumerate(envs)]
            ).astype(np.float32)
            for i, env in enumerate(envs):
                env.action_space.seed(args.seed + i)
        model = rmrl.Model(
            space.shape[0],
            actions.dim,
            actions.discrete,
            bins=args.policy_bins,
            critic=args.critic,
            policy=args.policy,
            **network_configuration(args),
        )
        optimizer = (
            optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
        )
        with jax.default_device(device):
            state = learner.init(model, optimizer, jax.random.key(args.seed))
            if args.load_replay:
                batches = [replay_io.load(path, args.env) for path in args.load_replay]
                batch = replay.Batch(*(np.concatenate(xs) for xs in zip(*batches)))
                memory = replay_io.seed(
                    initial,
                    args.capacity,
                    batch,
                    action_dim=actions.dim,
                    discrete=actions.discrete,
                    device=device,
                )
                preloaded = len(batch.reward)
                del batches, batch
            else:
                memory = replay.init(
                    jax.device_put(initial, device),
                    args.capacity,
                    () if actions.discrete else (actions.dim,),
                    np.int32 if actions.discrete else np.float32,
                )
                preloaded = 0
        update = learner.compile_updates(
            model,
            optimizer,
            args.gamma,
            args.batch_size,
            args.update_chunk,
            args.mode,
            detach_value=args.detach_value,
            regret_gap=args.regret_gap,
        )
        update_tail = None
        if offline_updates is not None:
            tail = offline_updates % args.update_chunk
            update_tail = (
                learner.compile_updates(
                    model,
                    optimizer,
                    args.gamma,
                    args.batch_size,
                    tail,
                    args.mode,
                    detach_value=args.detach_value,
                    regret_gap=args.regret_gap,
                )
                if tail
                else None
            )
            mailbox = None
        else:
            mailbox = collector.Mailbox(
                collector.ActorSnapshot(
                    0, collector.cpu_snapshot(state.params.actor, cpu)
                )
            )

        def evaluate_snapshot(actor: rmrl.Actor, v: int, steps: int) -> LogRecord:
            result = collector.evaluate(
                args.env,
                model,
                actions,
                actor,
                cpu,
                args.eval_episodes,
                100000 + args.seed * 100,
            )
            return dict(result, **{"eval/env_steps": steps, "eval/actor_version": v})

        def evaluate_device_snapshot(actor: rmrl.Actor, v: int) -> LogRecord:
            return evaluate_snapshot(collector.cpu_snapshot(actor, cpu), v, 0)

        def log_rollouts() -> None:
            while not events.empty():
                episode = events.get()
                log(
                    {
                        "rollout/env_steps": episode.env_step,
                        "rollout/actor_version": episode.actor_version,
                        "rollout/episode_return": episode.episode_return,
                        "rollout/episode_length": episode.length,
                        "rollout/terminated": episode.terminated,
                        "rollout/truncated": episode.truncated,
                    }
                )

        start = last_log = last_publish = monotonic()
        accepted = updates = submitted = 0
        terminated = truncated = 0
        scans: ScanPipeline[learner.State, dict[str, jax.Array]] = ScanPipeline()
        pending: Future[collector.ActorSnapshot] | None = None
        evaluation: Future[LogRecord] | None = None
        next_eval = args.eval_every
        metrics = {}
        behavior_version = 0
        collection = None
        if mailbox is not None:
            collection = workers.submit(
                collector.collect,
                envs,
                initial,
                actions,
                model,
                mailbox,
                incoming,
                stop,
                steps=args.steps,
                warmup=args.warmup,
                epsilon=args.epsilon,
                chunk=args.collect_chunk,
                seed=args.seed,
                cpu=cpu,
                events=events,
            )
        while True:
            if collection is not None and collection.done():
                collection.result()
            # Bounded collection queue and bounded dispatch: no runaway
            # command backlog, no ratio linking updates to data collection.
            received = False
            for _ in range(0 if offline else 2):
                try:
                    chunk = incoming.get_nowait()
                except Empty:
                    break
                behavior_version = chunk.actor_version
                steps = chunk.steps
                memory = replay.append_many(memory, jax.device_put(steps, device))
                accepted += int(steps.reward.size)
                terminated += int(np.count_nonzero(steps.terminated))
                truncated += int(np.count_nonzero(steps.truncated))
                received = True
            if received and progress_update is not None:
                progress_update(accepted)
            if mailbox is not None and pending is not None and pending.done():
                mailbox.publish(pending.result())
                pending = None
            if evaluation is not None and evaluation.done():
                log(evaluation.result())
                evaluation = None
            if offline_updates is not None:
                if offline_updates <= submitted:
                    break
            elif (
                collection is not None
                and collection.done()
                and incoming.empty()
                and not received
            ):
                break
            if collection is not None and accepted + preloaded < max(
                args.warmup, args.batch_size
            ):
                # Before warmup, block only the otherwise-idle learner.
                if not received:
                    wait((collection,), timeout=0.002)
                continue
            # >=3 nodes/lane guarantees at least one valid edge after steps.
            count = args.update_chunk
            run = update
            if offline_updates is not None and offline_updates - submitted < count:
                count = offline_updates - submitted
                assert update_tail is not None
                run = update_tail
            state, scan_metrics = run(state, memory)
            submitted += count
            completed = scans.submit(submitted, state, scan_metrics)
            if completed is None:
                # Prime the pipeline; do not synchronize the first scan.
                continue
            updates, ready_state, metrics = completed
            if offline and progress_update is not None:
                progress_update(updates)
            now = monotonic()
            if (
                mailbox is not None
                and args.publish_seconds <= now - last_publish
                and pending is None
            ):
                actor = ready_state.params.actor  # immutable, completed scan
                jax.tree.map(lambda x: x.copy_to_host_async(), actor)
                pending = workers.submit(
                    lambda actor, version: collector.ActorSnapshot(
                        version, collector.cpu_snapshot(actor, cpu)
                    ),
                    actor,
                    updates,
                )
                last_publish = now
            progress = updates if offline else accepted
            if (
                args.eval_every
                and args.eval_episodes
                and next_eval <= progress
                and evaluation is None
            ):
                if mailbox is None:
                    actor = ready_state.params.actor
                    jax.tree.map(lambda x: x.copy_to_host_async(), actor)
                    evaluation = workers.submit(
                        evaluate_device_snapshot, actor, updates
                    )
                else:
                    snapshot = mailbox.get()
                    evaluation = workers.submit(
                        evaluate_snapshot, snapshot.actor, snapshot.version, accepted
                    )
                next_eval = (progress // args.eval_every + 1) * args.eval_every
            log_rollouts()
            if args.log_seconds <= now - last_log:
                values: LogRecord = {f"train/{k}": float(v) for k, v in metrics.items()}
                if not all(np.isfinite(v) for v in values.values()):
                    raise FloatingPointError("nonfinite training metrics")
                elapsed = now - start
                values.update(
                    env_steps=accepted,
                    updates=updates,
                    wall_time_s=elapsed,
                    **{
                        "collection/terminated": terminated,
                        "collection/truncated": truncated,
                    },
                    replay_size=int(memory.index.size),
                    replay_preloaded=preloaded,
                    transitions_per_s=accepted / elapsed,
                    updates_per_s=updates / elapsed,
                )
                if mailbox is not None:
                    values.update(
                        samples_per_transition=updates
                        * args.batch_size
                        / max(accepted, 1),
                        collector_version=behavior_version,
                        published_version=mailbox.get().version,
                    )
                log(values)
                last_log = now
        if collection is not None:
            collection.result()
        # Account for the last submitted scan before final metrics/evaluation.
        for updates, _, metrics in scans.drain():
            if offline and progress_update is not None:
                progress_update(updates)
        jax.block_until_ready(memory)
        log_rollouts()
        if pending is not None:
            pending.result()
        if evaluation is not None:
            log(evaluation.result())
        elapsed = monotonic() - start
        result: LogRecord = {
            "env_steps": accepted,
            "updates": updates,
            "wall_time_s": elapsed,
            "replay_size": int(memory.index.size),
            "replay_preloaded": preloaded,
            "transitions_per_s": accepted / max(elapsed, 1e-9),
            "updates_per_s": updates / max(elapsed, 1e-9),
        }
        result.update(
            {
                "collection/terminated": terminated,
                "collection/truncated": truncated,
            }
        )
        result.update({f"train/{k}": float(v) for k, v in metrics.items()})
        log(result)
        if args.eval_episodes:
            actor = collector.cpu_snapshot(state.params.actor, cpu)
            log(
                dict(
                    collector.evaluate(
                        args.env,
                        model,
                        actions,
                        actor,
                        cpu,
                        args.eval_episodes,
                        100000 + args.seed * 100,
                    ),
                    **{"eval/env_steps": accepted, "eval/actor_version": updates},
                )
            )
        if args.save_replay:
            replay_io.save(args.save_replay, replay_io.export(memory), args.env)
        return result
    finally:
        stop.set()
        workers.shutdown(wait=True, cancel_futures=True)
        for env in envs:
            env.close()


def add_network_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--architecture",
        choices=networks.ARCHITECTURES,
        default="silu",
        help="hidden network shared by the actor and critic heads",
    )
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    parser.add_argument(
        "--initializer",
        choices=networks.INITIALIZERS,
        default="native",
        help="legacy uses the tanh baseline's affine initializer for any architecture",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=64,
        help="continuous regret embedding width, independent of hidden widths",
    )


class NetworkConfig(TypedDict):
    hidden: tuple[int, ...]
    architecture: str
    initializer: str
    feature_dim: int


def network_configuration(args: argparse.Namespace) -> NetworkConfig:
    return {
        "hidden": tuple(args.hidden),
        "architecture": args.architecture,
        "initializer": args.initializer,
        "feature_dim": args.feature_dim,
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument(
        "--offline-updates",
        type=int,
        help="train for exactly this many updates on frozen --load-replay (no collection)",
    )
    p.add_argument("--capacity", type=int, default=1_000_000)
    p.add_argument(
        "--load-replay",
        action="append",
        default=[],
        help="preload a transition archive; repeat to combine files",
    )
    p.add_argument("--save-replay", help="save the final replay as an NPZ archive")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--warmup", type=int, default=1024)
    add_network_arguments(p)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    p.add_argument(
        "--mode",
        choices=("double", "exact", "single", "single-exact"),
        default="double",
    )
    p.add_argument(
        "--regret-gap",
        choices=rmrl.REGRET_GAPS,
        default="squared",
        help="power of the regret inside the single or single-exact policy expectation",
    )
    p.add_argument(
        "--critic",
        choices=("anchored", "direct"),
        default="anchored",
        help="direct Q head (discrete only) or anchored V-D critic",
    )
    p.add_argument(
        "--detach-value",
        action="store_true",
        help="stop the gradient through successor V only",
    )
    p.add_argument(
        "--policy",
        choices=simplex.POLICIES,
        default="softmax",
        help="experimental discrete projected probability field, with/without replay transfer",
    )
    p.add_argument("--policy-bins", type=int, default=16)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--collect-chunk", type=int, default=32)
    p.add_argument("--update-chunk", type=int, default=16)
    p.add_argument("--publish-seconds", type=float, default=1.0)
    p.add_argument("--log-seconds", type=float, default=2.0)
    p.add_argument(
        "--eval-every",
        type=int,
        default=5000,
        help="evaluation interval in environment steps (online) or updates (offline)",
    )
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="zoorkhaneh")
    p.add_argument("--wandb-name")
    return p


def main() -> None:
    p = parser()
    args = p.parse_args()
    if (
        min(
            args.envs,
            args.steps,
            args.capacity,
            args.batch_size,
            *args.hidden,
            args.collect_chunk,
            args.update_chunk,
            args.feature_dim,
        )
        < 1
        or args.capacity % args.envs
        or args.capacity // args.envs < 3
        or 2**31 <= args.capacity
        or args.warmup < 0
        or args.policy_bins < 2
        or args.eval_every < 0
        or args.eval_episodes < 0
        or not 0 <= args.gamma <= 1
        or not 0 <= args.epsilon <= 1
        or not all(
            np.isfinite(x) and 0 < x
            for x in (args.lr, args.publish_seconds, args.log_seconds)
        )
    ):
        p.error("invalid configuration")
    if args.offline_updates is not None and (
        args.offline_updates < 1 or not args.load_replay
    ):
        p.error("--offline-updates requires a positive budget and --load-replay")
    if args.wandb:
        import wandb

        with wandb.init(
            project=args.wandb_project, name=args.wandb_name, config=vars(args)
        ) as run:
            offline = args.offline_updates is not None
            for axis, metrics in [
                (
                    "updates" if offline else "env_steps",
                    ["train/*", "collection/*", "transitions_per_s", "updates_per_s"],
                ),
                ("rollout/env_steps", ["rollout/*"]),
                ("eval/actor_version" if offline else "eval/env_steps", ["eval/*"]),
            ]:
                run.define_metric(axis)
                for metric in metrics:
                    run.define_metric(metric, step_metric=axis)
            with TrainingProgress(args) as progress:

                def log(values: LogRecord) -> None:
                    run.log(values)
                    progress(values)

                train(args, log, progress_update=progress.advance)
    else:
        with TrainingProgress(args) as progress:
            train(args, progress, progress_update=progress.advance)


if __name__ == "__main__":
    main()
