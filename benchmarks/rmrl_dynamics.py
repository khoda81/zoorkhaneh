"""Frozen RMRL probes using the production objective, sampler, and updates."""

import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax

from zoorkhaneh import collector, learner, replay, replay_io, rmrl
from zoorkhaneh.progress import TrainingProgress
from zoorkhaneh.train import parser


def evaluation(envs, actions, policy, seed):
    obs = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(envs)])
    key = jax.random.key(seed)
    done = np.zeros(len(envs), bool)
    terminated, truncated = done.copy(), done.copy()
    returns = np.zeros(len(envs))
    lengths = np.zeros(len(envs), np.int32)
    while not done.all():
        key, sub = jax.random.split(key)
        act = np.asarray(policy(obs.astype(np.float32), sub))
        for i in np.flatnonzero(~done):
            obs[i], reward, terminated[i], truncated[i], _ = envs[i].step(
                actions.native(act[i])
            )
            returns[i] += reward
            lengths[i] += 1
        done = terminated | truncated
    return {
        "returns": returns.tolist(),
        "mean_return": float(returns.mean()),
        "lengths": lengths.tolist(),
        "terminated": terminated.tolist(),
        "truncated": truncated.tolist(),
    }


def logger(stack, path, config, use_wandb):
    path.mkdir(parents=True, exist_ok=True)
    history = stack.enter_context((path / "history.jsonl").open("x"))
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    run = None
    if use_wandb:
        import wandb

        run = stack.enter_context(
            wandb.init(
                project=config.get("wandb_project", "zoorkhaneh"),
                name=path.name,
                dir=path,
                config=config,
            )
        )
        run.define_metric("updates")
        run.define_metric("eval/*", step_metric="updates")
        run.define_metric("train/*", step_metric="updates")
        run.define_metric("probe/*", step_metric="updates")

    def log(row):
        history.write(json.dumps(row, allow_nan=False) + "\n")
        history.flush()
        if run is not None:
            run.log(row)

    return log


def checkpoint_leaves(state):
    state = state._replace(key=jax.random.key_data(state.key))
    return {f"state_{i}": leaf for i, leaf in enumerate(jax.tree.leaves(state))}


def restore(template, path, device):
    raw_template = template._replace(key=jax.random.key_data(template.key))
    leaves, structure = jax.tree.flatten(raw_template)
    with np.load(path, allow_pickle=False) as data:
        arrays = [data[f"state_{i}"] for i in range(len(leaves))]
        if len(leaves) != sum(k.startswith("state_") for k in data.files) or any(
            a.shape != x.shape or a.dtype != x.dtype for a, x in zip(arrays, leaves)
        ):
            raise ValueError("trace must use the same model and optimizer as this run")
        leaves = [jax.device_put(a, device) for a in arrays]
    state = jax.tree.unflatten(structure, leaves)
    return state._replace(key=jax.random.wrap_key_data(state.key))


def probe_values(model, params, batch, gamma):
    s, a, r, mask, sn = batch
    if model.discrete:
        regret = rmrl.all_distances(params, s, critic=model.critic)
        log_prob = jax.nn.log_softmax(rmrl.mlp(params.actor[0], s))
        prob = jnp.exp(log_prob)
        entropy = -(prob * log_prob).sum(-1)
        anchor = regret.argmin(-1)
        selected = jnp.take_along_axis(regret, a[:, None], -1)[:, 0]
        actor_gap = (prob * regret**2).sum(-1)
    else:
        actor_action = rmrl.greedy(model, params.actor, s)
        selected, policy_regret = rmrl.continuous_distances(
            model, params, s, (a, actor_action)
        )
        regret = jnp.stack((selected, policy_regret), -1)
        anchor = jnp.tanh(rmrl.mlp(params.anchor, s))
        # Conditional probabilities at the preceding greedy coordinates.
        log_prob = jnp.stack(
            [
                jax.nn.log_softmax(
                    rmrl.mlp(net, jnp.concatenate((s, actor_action[:, :i]), axis=-1))
                )
                for i, net in enumerate(params.actor)
            ],
            axis=1,
        )
        prob = jnp.exp(log_prob)
        entropy = -(prob * log_prob).sum(-1)
        actor_gap = policy_regret**2
    if model.critic == "direct":
        q = rmrl.mlp(params.feature, s)
        v = q.max(-1)
        vn = rmrl.mlp(params.feature, sn).max(-1)
    else:
        v, vn = rmrl.mlp(params.value, jnp.stack((s, sn)))[..., 0]
        q = v[:, None] - regret
    residual = r + gamma * jnp.where(mask, vn, 0.0) - v + selected
    return {
        "q": q,
        "v": v,
        "next_v": vn,
        "regret": regret,
        "residual": residual,
        "prob": prob,
        "entropy": entropy,
        "anchor": anchor,
        "actor_gap": actor_gap,
    }


def flatten(tree):
    return jnp.concatenate([x.ravel() for x in jax.tree.leaves(tree)])


def differential(model, opt, args, state, memory):
    """Probe exactly the next sampled batch and actor draw without advancing either key."""
    key, batch = replay.sample(memory, state.key, args.batch_size)
    _, sub = jax.random.split(key)

    def parts(params):
        _, full = rmrl.loss(model, params, batch, sub, args.gamma, args.mode)
        _, semi = rmrl.loss(
            model, params, batch, sub, args.gamma, args.mode, detach_value=True
        )
        return (full["bellman_loss"], semi["bellman_loss"], full["actor_gap_loss"])

    jacobian = jax.jacrev(parts)(state.params)
    bellman, current, gap = map(flatten, jacobian)
    total_grad = jax.tree.map(jnp.add, jacobian[int(args.detach_value)], jacobian[2])
    delta, _ = opt.update(total_grad, state.optimizer, state.params)
    return {
        "grad_bellman": bellman,
        "grad_current": current,
        "grad_successor": bellman - current,
        "grad_gap": gap,
        "optimizer_delta": flatten(delta),
        "grad_gap_actor": flatten(jacobian[2].actor),
        "optimizer_delta_actor": flatten(delta.actor),
    }


def summarize_probe(values, diffs, batch):
    r = values["residual"]
    result = {
        "mean_v": float(np.mean(values["v"])),
        "rms_td": float(np.sqrt(np.mean(r**2))),
        "rms_regret": float(np.sqrt(np.mean(values["regret"] ** 2))),
        "mean_entropy": float(np.mean(values["entropy"])),
        "gap": float(np.mean(values["actor_gap"])),
    }
    if (~batch.bootstrap).any():
        result["terminal_rms_td"] = float(np.sqrt(np.mean(r[~batch.bootstrap] ** 2)))
    if not diffs:
        return result
    result.update({k + "_norm": float(np.linalg.norm(v)) for k, v in diffs.items()})
    result["full_slope_along_update"] = float(
        (diffs["grad_bellman"] + diffs["grad_gap"]) @ diffs["optimizer_delta"]
    )
    return result


def main():
    cli = parser()
    cli.description = __doc__
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--trace",
        action="store_true",
        help="save tensors and learner state at each evaluation",
    )
    cli.add_argument(
        "--from-trace", type=Path, help="branch from a saved learner state"
    )
    cli.add_argument("--reset-optimizer", action="store_true")
    cli.add_argument(
        "--freeze",
        choices=("actor", "critic"),
        help="hold one parameter block fixed in a fork",
    )
    cli.add_argument("--eval-seed", type=int, default=100000)
    args = cli.parse_args()
    if not (
        args.load_replay
        and args.offline_updates
        and args.eval_every
        and args.eval_episodes
    ):
        cli.error("requires frozen replay, positive update and evaluation budgets")
    if args.eval_every % args.update_chunk:
        cli.error("evaluation interval must be divisible by the scan length")
    with ExitStack() as stack:
        eval_envs = [
            stack.enter_context(gym.make(args.env)) for _ in range(args.eval_episodes)
        ]
        env = eval_envs[0]
        actions = collector.ActionSpace.from_env(env)
        model = rmrl.Model(
            env.observation_space.shape[0],
            actions.dim,
            actions.discrete,
            tuple(args.hidden),
            args.policy_bins,
            critic=args.critic,
        )
        opt = optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
        if args.freeze:
            base = opt

            def freeze_step(grads, state, params):
                delta, state = base.update(grads, state, params)
                zeros = jax.tree.map(jnp.zeros_like, delta)
                if args.freeze == "actor":
                    return delta._replace(actor=zeros.actor), state
                return zeros._replace(actor=delta.actor), state

            opt = optax.GradientTransformation(base.init, freeze_step)
        device = jax.devices(args.device)[0]
        cpu = jax.devices("cpu")[0]
        batches = [replay_io.load(p, args.env) for p in args.load_replay]
        data = replay.Batch(*(np.concatenate(cols) for cols in zip(*batches)))
        initial = np.zeros((args.envs, model.obs_dim), np.float32)
        memory = replay_io.seed(
            initial,
            args.capacity,
            data,
            action_dim=actions.dim,
            discrete=actions.discrete,
            device=device,
        )
        run_chunk = learner.compile_updates(
            model,
            opt,
            args.gamma,
            args.batch_size,
            args.update_chunk,
            args.mode,
            detach_value=args.detach_value,
        )
        remainder = args.offline_updates % args.update_chunk
        run_tail = (
            learner.compile_updates(
                model,
                opt,
                args.gamma,
                args.batch_size,
                remainder,
                args.mode,
                detach_value=args.detach_value,
            )
            if remainder
            else None
        )
        with jax.default_device(device):
            state = learner.init(model, opt, jax.random.key(args.seed))
        if args.from_trace:
            state = restore(state, args.from_trace, device)
            if args.reset_optimizer:
                state = state._replace(optimizer=opt.init(state.params))
        log = logger(
            stack,
            args.output,
            json.loads(json.dumps(vars(args), default=str)),
            args.wandb,
        )
        rng = np.random.default_rng(20261208)
        ids = rng.choice(
            len(data.reward), size=min(512, len(data.reward)), replace=False
        )
        terminals = np.flatnonzero(~data.bootstrap)
        terminals = rng.choice(terminals, size=min(128, len(terminals)), replace=False)
        if len(data.reward) <= 1024:
            ids = np.arange(len(data.reward))
        else:
            ids = np.unique(np.concatenate((ids, terminals)))
        probe = replay.Batch(*(x[ids] for x in data))
        device_probe = jax.device_put(probe, device)
        if args.trace:
            np.savez_compressed(args.output / "probe.npz", ids=ids, **probe._asdict())
        inspect = jax.jit(lambda p, batch: probe_values(model, p, batch, args.gamma))
        gradients = (
            jax.jit(lambda s, mem: differential(model, opt, args, s, mem))
            if args.trace
            else None
        )
        sample = jax.jit(lambda p, s, k: rmrl.draw(model, p.actor, s, k)[0])
        actor = jax.jit(lambda p, s, k: rmrl.greedy(model, p.actor, s))
        critic = jax.jit(
            lambda p, s, k: (
                rmrl.all_distances(p, s, critic=model.critic).argmin(-1)
                if model.discrete
                else jnp.tanh(rmrl.mlp(p.anchor, s))
            )
        )
        with TrainingProgress(args) as progress:
            last_log = start = monotonic()
            update = 0
            metrics = {}
            while True:
                if update % args.eval_every == 0 or update == args.offline_updates:
                    snapshot = collector.cpu_snapshot(state.params, cpu)
                    row = {
                        "updates": update,
                        "eval/env_steps": 0,
                        "eval/actor_version": update,
                    }
                    with jax.default_device(cpu):
                        for label, fn in (
                            ("sample", sample),
                            ("actor", actor),
                            ("critic", critic),
                        ):
                            result = evaluation(
                                eval_envs,
                                actions,
                                partial(fn, snapshot),
                                args.eval_seed,
                            )
                            row.update(
                                {f"eval/{label}_{k}": v for k, v in result.items()}
                            )
                    values = jax.device_get(inspect(state.params, device_probe))
                    diffs = (
                        jax.device_get(gradients(state, memory))
                        if gradients is not None
                        else {}
                    )
                    row.update(
                        {
                            f"probe/{k}": v
                            for k, v in summarize_probe(values, diffs, probe).items()
                        }
                    )
                    if args.trace:
                        np.savez_compressed(
                            args.output / f"trace-{update:06}.npz",
                            **values,
                            **diffs,
                            **jax.device_get(checkpoint_leaves(state)),
                        )
                    log(row)
                    progress(row)
                if update == args.offline_updates:
                    break
                count = min(args.update_chunk, args.offline_updates - update)
                state, metrics = (
                    run_chunk if count == args.update_chunk else run_tail
                )(state, memory)
                jax.block_until_ready(metrics)
                update += count
                progress.advance(update)
                now = monotonic()
                if args.log_seconds <= now - last_log or update == args.offline_updates:
                    row = {
                        "updates": update,
                        "env_steps": 0,
                        "updates_per_s": update / (now - start),
                        **{f"train/{k}": float(v) for k, v in metrics.items()},
                    }
                    log(row)
                    progress(row)
                    last_log = now


if __name__ == "__main__":
    main()
