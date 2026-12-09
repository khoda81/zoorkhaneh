"""Frozen RMRL probes using the production objective, sampler, and updates."""

import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from typing import cast

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax

from zoorkhaneh import collector, learner, networks, replay, replay_io, rmrl
from zoorkhaneh.progress import TrainingProgress
from zoorkhaneh.train import network_configuration, parser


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
        run.define_metric("activation/*", step_metric="updates")

    def log(row):
        history.write(json.dumps(row, allow_nan=False) + "\n")
        history.flush()
        if run is not None:
            run.log(row)

    return log


def checkpoint_leaves(state):
    state = state._replace(key=jax.random.key_data(state.key))
    return {f"state_{i}": leaf for i, leaf in enumerate(jax.tree.leaves(state))}


def validate_checkpoint_architecture(path, architecture):
    config = Path(path).with_name("config.json")
    if config.is_file():
        recorded = json.loads(config.read_text()).get("architecture", "tanh")
        if recorded != architecture:
            raise ValueError(
                f"checkpoint architecture is {recorded}, expected {architecture}"
            )


def restore(template, path, device, *, architecture=None):
    if architecture is not None:
        validate_checkpoint_architecture(path, architecture)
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
        regret = rmrl.all_distances(model, params, s)
        log_prob = jax.nn.log_softmax(model.apply(params.actor[0], s))
        prob = jnp.exp(log_prob)
        entropy = -(prob * log_prob).sum(-1)
        anchor = regret.argmin(-1)
        selected = jnp.take_along_axis(regret, a[:, None], -1)[:, 0]
        linear_gap = (prob * regret).sum(-1)
        actor_gap = (prob * regret**2).sum(-1)
    else:
        actor_action = rmrl.greedy(model, params.actor, s)
        selected, policy_regret = rmrl.continuous_distances(
            model, params, s, (a, actor_action)
        )
        regret = jnp.stack((selected, policy_regret), -1)
        anchor = jnp.tanh(model.apply(params.anchor, s))
        # Conditional probabilities at the preceding greedy coordinates.
        log_prob = jnp.stack(
            [
                jax.nn.log_softmax(
                    model.apply(net, jnp.concatenate((s, actor_action[:, :i]), axis=-1))
                )
                for i, net in enumerate(params.actor)
            ],
            axis=1,
        )
        prob = jnp.exp(log_prob)
        entropy = -(prob * log_prob).sum(-1)
        linear_gap = policy_regret
        actor_gap = policy_regret**2
    if model.critic == "direct":
        q = model.apply(params.feature, s)
        v = q.max(-1)
        vn = model.apply(params.feature, sn).max(-1)
    else:
        v, vn = model.apply(params.value, jnp.stack((s, sn)))[..., 0]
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
        "linear_gap": linear_gap,
        "actor_gap": actor_gap,
    }


def evaluation_probe(model, params, batch, gamma):
    result = probe_values(model, params, batch, gamma)
    if model.discrete:
        return {
            **result,
            "policy_linear_regret": result["linear_gap"],
            "policy_squared_regret": result["actor_gap"],
        }
    keys = jax.random.split(jax.random.key(42), 8)
    draws = jax.vmap(lambda k: rmrl.draw(model, params.actor, batch.obs, k).action)(
        keys
    )
    regret = rmrl.continuous_distances(model, params, batch.obs, tuple(draws))
    return {
        **result,
        "policy_linear_regret": regret.mean(0),
        "policy_squared_regret": (regret**2).mean(0),
    }


def scale_initial_critic(model, params, scale):
    """Change reward units at initialization while holding the actor fixed."""

    def output_scale(weights, ratio):
        w, bias = weights.affine[-1]
        return weights._replace(
            affine=(*weights.affine[:-1], (w * ratio, bias * ratio))
        )

    if model.critic == "direct":
        return params._replace(feature=output_scale(params.feature, scale))
    return params._replace(
        value=output_scale(params.value, scale),
        feature=output_scale(params.feature, scale**0.5),
    )


def flatten(tree):
    return jnp.concatenate([x.ravel() for x in jax.tree.leaves(tree)])


def parameter_count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def activation_stats(
    architecture: str,
    net: networks.Weights,
    obs: jax.Array,
    name: str,
) -> dict[str, jax.Array]:
    trace = networks.forward(net, obs, architecture, record=True)
    stats = {
        f"activation/{name}/output_rms": jnp.sqrt(jnp.mean(trace.output**2)),
        f"activation/{name}/output_absmax": jnp.max(jnp.abs(trace.output)),
    }
    for i, layer in enumerate(trace.layers):
        pre = layer.preactivation
        if architecture == "tanh":
            slope = 1 - layer.activation**2
        else:
            sigmoid = jax.nn.sigmoid(pre)
            slope = sigmoid * (1 + pre * (1 - sigmoid))
        prefix = f"activation/{name}/{i + 1}"
        stats.update(
            {
                f"{prefix}/pre_rms": jnp.sqrt(jnp.mean(pre**2)),
                f"{prefix}/pre_absmax": jnp.max(jnp.abs(pre)),
                f"{prefix}/state_rms": jnp.sqrt(jnp.mean(layer.output**2)),
                f"{prefix}/low_slope_fraction": jnp.mean(jnp.abs(slope) < 0.05),
            }
        )
    return stats


def activation_probe(model, params, batch):
    stats = {}
    obs = batch.obs
    actions = rmrl.greedy(model, params.actor, obs)
    for i, net in enumerate(params.actor):
        inputs = (
            obs if model.discrete else jnp.concatenate((obs, actions[:, :i]), axis=-1)
        )
        stats.update(activation_stats(model.architecture, net, inputs, f"actor_{i}"))
    inputs = obs if model.discrete else jnp.concatenate((obs, batch.act), axis=-1)
    stats.update(
        activation_stats(model.architecture, params.feature, inputs, "feature")
    )
    if params.value:
        stats.update(activation_stats(model.architecture, params.value, obs, "value"))
    if params.anchor:
        stats.update(activation_stats(model.architecture, params.anchor, obs, "anchor"))
    return stats


def residual_gram(model, params, batch, gamma):
    """Row Gram matrix of full successor Bellman derivatives on the same small batch."""

    def residual(critic):
        return probe_values(model, rmrl.Params(params.actor, *critic), batch, gamma)[
            "residual"
        ]

    value, pullback = jax.vjp(residual, params[1:])
    _, pushforward = jax.linearize(residual, params[1:])
    return jax.lax.map(
        lambda row: pushforward(pullback(row)[0]),
        jnp.eye(value.size, dtype=value.dtype),
    )


def spectrum(gram):
    eigenvalues = np.linalg.eigvalsh((gram + gram.T) * 0.5)
    largest = float(eigenvalues[-1])
    resolved = eigenvalues[1e-6 * largest < eigenvalues]
    return {
        "probe/residual_gram_max": largest,
        "probe/residual_gram_rank": len(resolved),
        "probe/residual_gram_condition": largest / float(resolved[0])
        if len(resolved)
        else 0.0,
    }


def update_probe(model, opt, args, state, batch):
    """Measure the proposed step on a fixed replay probe without updating Adam."""
    _, key = jax.random.split(state.key)

    def loss(params):
        return rmrl.loss(
            model,
            params,
            batch,
            key,
            args.gamma,
            args.mode,
            detach_value=args.detach_value,
            regret_gap=args.regret_gap,
        )

    (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(state.params)
    delta, _ = opt.update(grads, state.optimizer, state.params)
    result = {f"probe/{k}": v for k, v in metrics.items()}
    for name, p, g, d in (
        ("actor", state.params.actor, grads.actor, delta.actor),
        ("critic", state.params[1:], grads[1:], delta[1:]),
    ):
        gnorm, dnorm = optax.tree.norm(g), optax.tree.norm(d)
        result.update(
            {
                f"probe/{name}_grad_norm": gnorm,
                f"probe/{name}_step_norm": dnorm,
                f"probe/{name}_relative_step": dnorm
                / jnp.maximum(optax.tree.norm(p), 1e-12),
            }
        )
    return result


def differential(model, opt, args, state, memory):
    """Probe exactly the next sampled batch and actor draw without advancing either key."""
    key, batch = replay.sample(memory, state.key, args.batch_size)
    _, sub = jax.random.split(key)

    def parts(params):
        _, full = rmrl.loss(
            model, params, batch, sub, args.gamma, args.mode, regret_gap=args.regret_gap
        )
        _, semi = rmrl.loss(
            model,
            params,
            batch,
            sub,
            args.gamma,
            args.mode,
            detach_value=True,
            regret_gap=args.regret_gap,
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
        "linear_regret": float(np.mean(values["policy_linear_regret"])),
        "squared_regret": float(np.mean(values["policy_squared_regret"])),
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


def main() -> None:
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
    cli.add_argument(
        "--reward-scale",
        type=float,
        default=1.0,
        help="change replay reward units and initial critic outputs together",
    )
    cli.add_argument(
        "--condition",
        action="store_true",
        help="probe the Bellman residual Jacobian at endpoints",
    )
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
    if not np.isfinite(args.reward_scale) or args.reward_scale <= 0:
        cli.error("reward scale must be finite and positive")
    if args.reward_scale != 1 and args.from_trace:
        cli.error("the reward-unit control uses fresh matched initializations")
    with ExitStack() as stack:
        eval_envs = [
            stack.enter_context(gym.make(args.env)) for _ in range(args.eval_episodes)
        ]
        env = eval_envs[0]
        actions = collector.ActionSpace(env.action_space)
        observation_shape = env.observation_space.shape
        assert observation_shape is not None
        model = rmrl.Model(
            observation_shape[0],
            actions.dim,
            actions.discrete,
            bins=args.policy_bins,
            critic=args.critic,
            **network_configuration(args),
        )
        opt = optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
        if args.freeze:
            base = opt

            def freeze_step(
                updates: optax.Updates,
                state: optax.OptState,
                params: optax.Params | None = None,
            ) -> tuple[optax.Updates, optax.OptState]:
                change, state = base.update(updates, state, params)
                delta = cast(rmrl.Params, change)
                zeros = jax.tree.map(jnp.zeros_like, delta)
                if args.freeze == "actor":
                    return delta._replace(actor=zeros.actor), state
                return zeros._replace(actor=delta.actor), state

            opt = optax.GradientTransformation(base.init, freeze_step)
        device = jax.devices(args.device)[0]
        cpu = jax.devices("cpu")[0]
        batches = [replay_io.load(p, args.env) for p in args.load_replay]
        data = replay.Batch(*(np.concatenate(cols) for cols in zip(*batches)))
        if args.reward_scale != 1:
            data = data._replace(reward=data.reward * np.float32(args.reward_scale))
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
            regret_gap=args.regret_gap,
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
                regret_gap=args.regret_gap,
            )
            if remainder
            else None
        )
        with jax.default_device(device):
            state = learner.init(model, opt, jax.random.key(args.seed))
            if args.reward_scale != 1:
                params = scale_initial_critic(model, state.params, args.reward_scale)
                state = state._replace(params=params, optimizer=opt.init(params))
        if args.from_trace:
            state = restore(
                state, args.from_trace, device, architecture=model.architecture
            )
            if args.reset_optimizer:
                state = state._replace(optimizer=opt.init(state.params))
        config = {
            **vars(args),
            "actor_parameters": parameter_count(state.params.actor),
            "critic_parameters": parameter_count(state.params[1:]),
        }
        log = logger(
            stack,
            args.output,
            json.loads(json.dumps(config, default=str)),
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
        ids = np.asarray(ids, dtype=np.intp)
        probe = replay.Batch(*(x[ids] for x in data))
        device_probe = jax.device_put(probe, device)
        if args.trace:
            np.savez_compressed(args.output / "probe.npz", ids=ids, **probe._asdict())
        inspect = jax.jit(
            lambda p, batch: evaluation_probe(model, p, batch, args.gamma)
        )
        activations = jax.jit(partial(activation_probe, model))
        step_probe = jax.jit(partial(update_probe, model, opt, args))
        gram = jax.jit(partial(residual_gram, model, gamma=args.gamma))
        gradients = (
            jax.jit(lambda s, mem: differential(model, opt, args, s, mem))
            if args.trace
            else None
        )
        sample = jax.jit(lambda p, s, k: rmrl.draw(model, p.actor, s, k).action)
        actor = jax.jit(lambda p, s, k: rmrl.greedy(model, p.actor, s))
        critic = jax.jit(
            lambda p, s, k: (
                rmrl.all_distances(model, p, s).argmin(-1)
                if model.discrete
                else jnp.tanh(model.apply(p.anchor, s))
            )
        )
        with TrainingProgress(args) as progress:
            last_log = start = monotonic()
            learner_s = 0.0
            warmed_s = 0.0
            warmed_updates = 0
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
                    observations = activations(state.params, device_probe)
                    step = step_probe(state, device_probe)
                    row.update(
                        {
                            k: float(v)
                            for k, v in jax.device_get({**observations, **step}).items()
                        }
                    )
                    if args.condition and update in (0, args.offline_updates):
                        small = jax.tree.map(lambda x: x[:32], device_probe)
                        matrix = np.asarray(gram(state.params, small))
                        row.update(spectrum(matrix))
                        np.save(args.output / f"residual-gram-{update:06}.npy", matrix)
                    if args.trace:
                        np.savez_compressed(
                            args.output / f"trace-{update:06}.npz",
                            **values,
                            **diffs,
                            **jax.device_get(checkpoint_leaves(state)),
                        )
                    elif update == args.offline_updates:
                        np.savez_compressed(
                            args.output / "final-state.npz",
                            **jax.device_get(checkpoint_leaves(state)),
                        )
                    log(row)
                    progress(row)
                if update == args.offline_updates:
                    break
                count = min(args.update_chunk, args.offline_updates - update)
                started = monotonic()
                run = run_chunk
                if count != args.update_chunk:
                    assert run_tail is not None
                    run = run_tail
                state, metrics = run(state, memory)
                jax.block_until_ready(metrics)
                elapsed = monotonic() - started
                learner_s += elapsed
                if update and count == args.update_chunk:
                    warmed_s += elapsed
                    warmed_updates += count
                update += count
                progress.advance(update)
                now = monotonic()
                if args.log_seconds <= now - last_log or update == args.offline_updates:
                    row = {
                        "updates": update,
                        "env_steps": 0,
                        "updates_per_s": update / (now - start),
                        "train/learner_seconds": learner_s,
                        "train/warm_updates_per_s": warmed_updates / warmed_s
                        if warmed_updates
                        else 0.0,
                        **{f"train/{k}": float(v) for k, v in metrics.items()},
                    }
                    log(row)
                    progress(row)
                    last_log = now


if __name__ == "__main__":
    main()
