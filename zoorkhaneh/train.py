"""Asynchronous CPU collection and device-resident split RMRL learning."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from queue import Empty, Queue, SimpleQueue
from threading import Event
from time import monotonic

import gymnasium as gym
import jax
import numpy as np
import optax

from . import actor_io, collector, learner, replay, replay_io, rmrl
from .config import TrainConfig, parse_config
from .dispatch import ScanPipeline
from .progress import LogRecord, TrainingObserver


def train(
    args: TrainConfig,
    log: Callable[[LogRecord], None] = print,
    *,
    progress_update: Callable[[int], None] | None = None,
    training_update: Callable[[int], None] | None = None,
) -> LogRecord:
    offline_updates = args.offline_updates
    offline = offline_updates is not None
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
        model = args.model(
            space.shape[0],
            actions.dim,
            actions.discrete,
            bins=args.policy_bins,
            critic=args.critic,
            policy=args.policy,
            hypotheses=args.hypotheses,
            latent_loss=args.latent_loss,
            evidence_beta=args.evidence_beta,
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
        if args.mutable_replay:
            if not hasattr(jax, "new_ref"):
                raise RuntimeError("--mutable-replay requires a JAX version with new_ref")
            memory = replay.as_refs(memory)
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
        def publish_actor(actor: rmrl.Actor, version: int) -> collector.ActorSnapshot:
            snapshot = collector.ActorSnapshot(version, collector.cpu_snapshot(actor, cpu))
            if args.actor_path is not None:
                actor_io.save(args.actor_path, args.env, model, snapshot)
            return snapshot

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
            mailbox = collector.Mailbox(publish_actor(state.params.actor, 0))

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
                device_steps = jax.device_put(steps, device)
                if args.mutable_replay:
                    replay.append_many_ref(memory, device_steps)
                else:
                    memory = replay.append_many(memory, device_steps)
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
            if training_update is not None:
                training_update(updates)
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
                    publish_actor,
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
                    replay_size=int(
                        memory.index.size[...] if args.mutable_replay else memory.index.size
                    ),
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
            if training_update is not None:
                training_update(updates)
            if offline and progress_update is not None:
                progress_update(updates)
        if args.mutable_replay:
            jax.block_until_ready(memory.index.size[...])
        else:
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
            "replay_size": int(
                memory.index.size[...] if args.mutable_replay else memory.index.size
            ),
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
        if args.actor_path is not None:
            publish_actor(state.params.actor, updates)
        if args.save_replay:
            snapshot = replay.snapshot_refs(memory) if args.mutable_replay else memory
            replay_io.save(args.save_replay, replay_io.export(snapshot), args.env)
        return result
    finally:
        stop.set()
        workers.shutdown(wait=True, cancel_futures=True)
        for env in envs:
            env.close()


def main() -> None:
    args = parse_config(TrainConfig)
    if args.wandb:
        import wandb

        with wandb.init(
            project=args.wandb_project, name=args.wandb_name, config=asdict(args)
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
            with TrainingObserver(args, run.log) as observer:
                train(
                    args,
                    observer,
                    progress_update=observer.advance,
                    training_update=observer.advance_updates,
                )
    else:
        with TrainingObserver(args) as observer:
            train(
                args,
                observer,
                progress_update=observer.advance,
                training_update=observer.advance_updates,
            )


if __name__ == "__main__":
    main()
