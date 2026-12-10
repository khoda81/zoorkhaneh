"""Asynchronous CPU collection and device-resident discrete learning."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
from threading import Event
from time import monotonic

import gymnasium as gym
import jax
import numpy as np
import optax

from . import actor_io, checkpoint, collector, learner, replay, replay_io
from .algorithms.discrete import DiscretePolicy, Parameters
from .config import TrainConfig
from .dispatch import ScanPipeline
from .model import ModelSpec
from .progress import LogRecord
from .rng import resolve_seed, spawn_seeds


def resolve_run_config(args: TrainConfig) -> TrainConfig:
    seed = args.seed
    if args.resume is not None:
        saved_seed = checkpoint.saved_config(checkpoint.metadata(args.resume)).get("seed")
        if saved_seed is not None:
            if seed is not None and seed != saved_seed:
                raise ValueError("resume requires the original run seed")
            seed = saved_seed
    return replace(args, seed=resolve_seed(seed))


def _initialize(
    args: TrainConfig,
    policy: DiscretePolicy,
    model: ModelSpec,
    optimizer: optax.GradientTransformation,
    space: gym.spaces.Box,
    initial: np.ndarray,
    actions: collector.ActionSpace,
    saved: checkpoint.Counters,
    cpu: jax.Device,
    device: jax.Device,
    learner_seed: int,
) -> tuple[learner.State, replay.Memory, checkpoint.Counters, int]:
    """Initialize or restore learner and replay on the selected default device."""
    offline = args.offline_updates is not None
    state = learner.init(policy, optimizer, jax.random.key(learner_seed))
    if args.init_actor is not None:
        source = actor_io.load(args.init_actor, cpu, observation_space=space)
        if source.env != args.env or not source.model.compatible(model):
            raise ValueError("--init-actor requires matching environment and model")
        params = jax.device_put(source.snapshot.actor, device)
        state = state._replace(params=params, optimizer=optimizer.init(params))
    if args.resume is not None:
        state, memory, saved = checkpoint.restore(
            args.resume, args, state, space.shape[0],
            () if actions.discrete else (actions.dim,),
            np.int32 if actions.discrete else np.float32, device,
        )
        if not offline:
            memory = replay.restart_lanes(memory, jax.device_put(initial, device))
        preloaded = saved.preloaded
    elif args.load_replay:
        batches = [replay_io.load(path, args.env) for path in args.load_replay]
        batch = replay.Batch(*(np.concatenate(xs) for xs in zip(*batches)))
        memory = replay_io.seed(
            initial,
            args.lane_capacity,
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
            args.lane_capacity,
            () if actions.discrete else (actions.dim,),
            np.int32 if actions.discrete else np.float32,
        )
        preloaded = 0
    # Keep all ring arrays and ref creation on the selected learner
    # device, even when JAX's process-wide default is different.
    memory = jax.device_put(memory, device)
    if args.mutable_replay:
        if not hasattr(jax, "new_ref"):
            raise RuntimeError("--mutable-replay requires a JAX version with new_ref")
        memory = replay.as_refs(memory)
    return state, memory, saved, preloaded


def train(
    args: TrainConfig,
    log: Callable[[LogRecord], None] = print,
    *,
    progress_update: Callable[[int], None] | None = None,
    training_update: Callable[[int], None] | None = None,
) -> LogRecord:
    args = resolve_run_config(args)
    saved = checkpoint.Counters()
    if args.resume is not None:
        saved = checkpoint.validate(checkpoint.metadata(args.resume), args)
    checkpoint_path = args.checkpoint_path or args.resume
    if checkpoint_path is not None and any(
        p is not None and Path(p).resolve() == Path(checkpoint_path).resolve()
        for p in (args.actor_path, args.save_replay, args.init_actor, *args.load_replay)
    ):
        raise ValueError("checkpoint path must be separate from actor and replay files")
    # Register cleanup immediately after acquisition. LIFO order signals
    # the collector before joining workers, then closes the environments.
    with ExitStack() as resources:
        envs = []
        for _ in range(1 if args.offline_updates is not None else args.envs):
            env = gym.make(args.env)
            resources.callback(env.close)
            envs.append(env)
        # Collection, publication and evaluation each need an independent slot.
        workers = ThreadPoolExecutor(max_workers=3)
        resources.callback(workers.shutdown, wait=True, cancel_futures=True)
        stop = Event()
        resources.callback(stop.set)
        return _run_training(
            args, saved, checkpoint_path, envs, workers, stop, log,
            progress_update=progress_update, training_update=training_update,
        )


def _run_training(
    args: TrainConfig,
    saved: checkpoint.Counters,
    checkpoint_path: str | None,
    envs: list[gym.Env],
    workers: ThreadPoolExecutor,
    stop: Event,
    log: Callable[[LogRecord], None],
    *,
    progress_update: Callable[[int], None] | None,
    training_update: Callable[[int], None] | None,
) -> LogRecord:
    """Run the asynchronous loop with already-owned resources."""
    seed = args.seed
    assert seed is not None, "resolve the run seed before training"
    offline_updates = args.offline_updates
    offline = offline_updates is not None
    learner_seed, collection_root, evaluation_seed = spawn_seeds(seed, 3)
    # Resume with fresh, separately seeded environment episodes.
    streams = spawn_seeds(collection_root, 2 * args.envs + 1, offset=saved.env_steps)
    collection_seed = streams[0]
    environment_seeds = streams[1:1 + args.envs]
    action_seeds = streams[1 + args.envs:]
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]  # None selects JAX's default backend.
    incoming: Queue[collector.ExperienceChunk] = Queue(maxsize=2)
    events: SimpleQueue[collector.EpisodeEnd] = SimpleQueue()
    space = envs[0].observation_space
    assert isinstance(space, gym.spaces.Box)
    assert len(space.shape) == 1, "replay currently requires flat observations"
    actions = collector.ActionSpace(envs[0].action_space)
    assert actions.discrete, "only the discrete learner is implemented"
    if offline:
        # Unlinked live heads are unused in frozen replay. No rollouts or resets.
        initial = np.zeros((args.envs, *space.shape), np.float32)
    else:
        initial = np.stack(
            [env.reset(seed=environment_seeds[i])[0] for i, env in enumerate(envs)]
        ).astype(np.float32)
        for i, env in enumerate(envs):
            env.action_space.seed(action_seeds[i])
    model = ModelSpec.from_space(args.model, space, actions.dim)
    policy = model.build(space)
    optimizer = (
        optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
    )
    with jax.default_device(device):
        state, memory, saved, preloaded = _initialize(
            args, policy, model, optimizer, space, initial, actions, saved,
            cpu, device, learner_seed,
        )
    update = learner.compile_updates(
        policy,
        optimizer,
        args.gamma,
        args.batch_size,
        args.update_chunk,
        args.temporal_size,
    )
    def publish_actor(actor: Parameters, version: int) -> collector.ActorSnapshot:
        snapshot = collector.ActorSnapshot(version, collector.cpu_snapshot(actor, cpu))
        if args.actor_path is not None:
            actor_io.save(args.actor_path, args.env, model, snapshot)
        return snapshot

    update_tail = None
    if offline_updates is not None:
        tail = (offline_updates - saved.updates) % args.update_chunk
        update_tail = (
            learner.compile_updates(
                policy,
                optimizer,
                args.gamma,
                args.batch_size,
                tail,
                args.temporal_size,
            )
            if tail
            else None
        )
        mailbox = None
    else:
        mailbox = collector.Mailbox(publish_actor(state.params, saved.updates))

    def evaluate_snapshot(actor: Parameters, v: int, steps: int) -> LogRecord:
        result = collector.evaluate(
            args.env,
            policy,
            actions,
            actor,
            cpu,
            args.eval_episodes,
            evaluation_seed,
        )
        return dict(result, **{"eval/env_steps": steps, "eval/actor_version": v})

    def evaluate_device_snapshot(actor: Parameters, v: int) -> LogRecord:
        return evaluate_snapshot(collector.cpu_snapshot(actor, cpu), v, 0)

    def log_rollouts() -> None:
        while not events.empty():
            episode = events.get()
            log(
                {
                    "rollout/env_steps": saved.env_steps + episode.env_step,
                    "rollout/actor_version": episode.actor_version,
                    "rollout/episode_return": episode.episode_return,
                    "rollout/episode_length": episode.length,
                    "rollout/terminated": episode.terminated,
                    "rollout/truncated": episode.truncated,
                }
            )

    start = last_log = last_publish = monotonic()
    accepted = last_reported_steps = saved.env_steps
    updates = submitted = saved.updates
    terminated, truncated = saved.terminated, saved.truncated
    if saved.updates and training_update is not None:
        training_update(updates)
    if progress_update is not None and (saved.updates if offline else saved.env_steps):
        progress_update(updates if offline else accepted)
    scans: ScanPipeline[learner.State, dict[str, jax.Array]] = ScanPipeline()
    pending: Future[collector.ActorSnapshot] | None = None
    evaluation: Future[LogRecord] | None = None
    base_progress = updates if offline else accepted
    next_eval = (base_progress // args.eval_every + 1) * args.eval_every if args.eval_every else 0
    next_checkpoint = (base_progress // args.checkpoint_every + 1) * args.checkpoint_every if args.checkpoint_every else 0
    metrics = {}
    behavior_version = saved.updates
    def drain_scans() -> None:
        nonlocal updates, metrics
        for updates, _, metrics in scans.drain():
            if training_update is not None:
                training_update(updates)
            if offline and progress_update is not None:
                progress_update(updates)

    def write_checkpoint() -> None:
        assert checkpoint_path is not None, "checkpoint writes require a destination"
        drain_scans()
        checkpoint.save(
            checkpoint_path, args, state, memory,
            checkpoint.Counters(
                accepted, updates, terminated, truncated, preloaded,
                saved.wall_time_s + monotonic() - start,
            ),
        )

    # IID replay sampling is with replacement: only nonemptiness is required.
    has_experience = bool(int(memory.index.size[...] if args.mutable_replay else memory.index.size))
    if offline:
        assert has_experience, "offline training requires at least one replay transition"
    collection = None
    if mailbox is not None:
        assert args.steps is not None
        collection = workers.submit(
            collector.collect,
            envs,
            initial,
            actions,
            policy,
            mailbox,
            incoming,
            stop,
            steps=args.steps - saved.env_steps,
            chunk=args.collect_chunk,
            jax_seed=collection_seed,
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
            accepted += int(np.count_nonzero(steps.valid))
            terminated += int(np.count_nonzero(steps.terminated))
            truncated += int(np.count_nonzero(steps.truncated))
            received = True
            if args.lane_capacity == 2:
                # Only the last tick's edges survive. Truncation padding
                # can evict every transition. Use the existing host batch,
                # not a device read that would synchronize the pipeline.
                has_experience = bool(np.any(steps.valid[-1]))
            else:
                has_experience = has_experience or bool(np.any(steps.valid))
        if received and progress_update is not None and accepted > last_reported_steps:
            progress_update(accepted)
            last_reported_steps = accepted
        if mailbox is not None and pending is not None and pending.done():
            mailbox.publish(pending.result())
            pending = None
        if evaluation is not None and evaluation.done():
            log(evaluation.result())
            evaluation = None
        progress = submitted if offline else accepted
        if checkpoint_path is not None and args.checkpoint_every and next_checkpoint <= progress:
            write_checkpoint()
            next_checkpoint = (progress // args.checkpoint_every + 1) * args.checkpoint_every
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
        if not has_experience:
            assert collection is not None
            # Wait for experience rather than stepping the optimizer on empty replay.
            if not received:
                wait((collection,), timeout=0.002)
            continue
        count = args.update_chunk
        run = update
        if offline_updates is not None and offline_updates - submitted < count:
            count = offline_updates - submitted
            assert update_tail is not None, "partial offline scan requires a compiled tail"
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
            actor = ready_state.params  # immutable, completed scan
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
                actor = ready_state.params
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
            elapsed = saved.wall_time_s + now - start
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
                    * args.batch_size * args.temporal_size
                    / max(accepted, 1),
                    collector_version=behavior_version,
                    published_version=mailbox.get().version,
                )
            log(values)
            last_log = now
    if collection is not None:
        collection.result()
    # Account for the last submitted scan before final metrics/evaluation.
    drain_scans()
    if checkpoint_path is not None:
        write_checkpoint()
    if args.mutable_replay:
        jax.block_until_ready(memory.index.size[...])
    else:
        jax.block_until_ready(memory)
    log_rollouts()
    if pending is not None:
        pending.result()
    if evaluation is not None:
        log(evaluation.result())
    elapsed = saved.wall_time_s + monotonic() - start
    result: LogRecord = {
        "seed": seed,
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
        actor = collector.cpu_snapshot(state.params, cpu)
        log(
            dict(
                collector.evaluate(
                    args.env,
                    policy,
                    actions,
                    actor,
                    cpu,
                    args.eval_episodes,
                    evaluation_seed,
                ),
                **{"eval/env_steps": accepted, "eval/actor_version": updates},
            )
        )
    if args.actor_path is not None:
        publish_actor(state.params, updates)
    if args.save_replay:
        snapshot = replay.snapshot_refs(memory) if args.mutable_replay else memory
        replay_io.save(args.save_replay, replay_io.export(snapshot), args.env)
    return result
