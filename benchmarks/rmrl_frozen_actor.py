"""Compare actor architectures against a fixed MountainCar grid critic."""

import argparse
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
from tqdm.auto import tqdm

from benchmarks.rmrl_dynamics import (
    activation_stats,
    evaluation,
    logger,
    parameter_count,
    restore,
    validate_checkpoint_architecture,
)
from zoorkhaneh import collector, learner, replay_io, rmrl, simplex
from zoorkhaneh.train import add_network_arguments, network_configuration

ENV_ID = "MountainCar-v0"
FISHER_DAMPING = 1e-3


def categorical_fisher(logits_fn, actor):
    logits, push = jax.linearize(logits_fn, actor)
    pull = jax.linear_transpose(push, actor)
    prob = jax.nn.softmax(logits)

    def product(vector):
        delta = push(vector)
        centered = delta - (prob * delta).sum(-1, keepdims=True)
        return pull(prob * centered / len(logits))[0]

    return product


def policy_direction(fisher, grad, optimizer):
    if optimizer == "sgd":
        return grad, jnp.nan

    def damped(vector):
        return jax.tree.map(lambda a, b: a + FISHER_DAMPING * b, fisher(vector), vector)

    direction, _ = jax.scipy.sparse.linalg.cg(damped, grad, tol=1e-4, maxiter=40)
    residual = jax.tree.map(lambda a, b: a - b, damped(direction), grad)
    relative_error = optax.tree.norm(residual) / jnp.maximum(
        optax.tree.norm(grad), 1e-30
    )
    return direction, relative_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_network_arguments(parser)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--critic-trace", type=Path, required=True)
    parser.add_argument("--actor-weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--criterion", choices=("regret", "clone"), default="regret")
    parser.add_argument("--policy", choices=simplex.POLICIES, default="softmax")
    parser.add_argument("--regret-gap", choices=rmrl.REGRET_GAPS, default="squared")
    parser.add_argument(
        "--state-normalize",
        action="store_true",
        help="divide regret by each state's maximum",
    )
    parser.add_argument(
        "--actor-optimizer",
        choices=("adam", "sgd", "natural"),
        default="adam",
        help="SGD and natural gradient match the first Adam step's Fisher length",
    )
    parser.add_argument("--updates", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=512)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.updates,
            args.chunk,
            args.eval_every,
            args.eval_episodes,
            args.batch_size,
        )
        < 1
    ):
        parser.error("budgets must be positive")
    if args.updates % args.chunk or args.eval_every % args.chunk:
        parser.error("budgets must divide into full chunks")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if (args.state_normalize or args.actor_optimizer != "adam") and (
        args.criterion != "regret"
        or args.regret_gap != "linear"
        or (args.state_normalize and args.actor_optimizer != "adam")
    ):
        parser.error("interventions are separate experiments on linear regret")

    if args.policy != "softmax" and (
        args.criterion != "regret"
        or args.regret_gap != "squared"
        or args.state_normalize
        or args.actor_optimizer != "adam"
        or args.actor_weights
    ):
        parser.error(
            "simplex benchmark is a cold-start squared-regret comparison with Adam"
        )

    data = replay_io.load(args.grid, ENV_ID)
    states, source, multiplicity = np.unique(
        data.obs, axis=0, return_inverse=True, return_counts=True
    )
    unique_actions = np.unique(np.stack((source, data.act), axis=-1), axis=0)
    if not (multiplicity == 3).all() or len(unique_actions) != len(data.act):
        raise ValueError(
            "requires an equal-weight grid with all three actions at every state"
        )
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]
    opt = optax.adam(args.lr)
    model = rmrl.Model(
        2, 3, True, critic="direct", policy=args.policy, **network_configuration(args)
    )
    fixed = rmrl.Model(2, 3, True, critic="direct", architecture="tanh")
    with jax.default_device(device):
        template = learner.init(fixed, opt, jax.random.key(0))
        frozen = restore(
            template, args.critic_trace, device, architecture=fixed.architecture
        ).params.feature
        initial = learner.init(model, opt, jax.random.key(args.seed))
        actor = initial.params.actor
        if args.actor_weights:
            validate_checkpoint_architecture(args.actor_weights, model.architecture)
            leaves, structure = jax.tree.flatten(actor)
            with np.load(args.actor_weights, allow_pickle=False) as file:
                arrays = [file[f"arr_{i}"] for i in range(len(file.files))]
            if len(arrays) != len(leaves) or any(
                x.shape != y.shape or x.dtype != y.dtype for x, y in zip(arrays, leaves)
            ):
                raise ValueError(
                    "actor checkpoint must match the requested architecture"
                )
            actor = jax.tree.unflatten(structure, jax.device_put(arrays, device))
        state = opt.init(actor)
        key = initial.key
        obs = jax.device_put(states, device)
        q = jax.jit(fixed.apply)(frozen, obs)
        regrets = q.max(-1, keepdims=True) - q
        regrets_sq = jnp.square(regrets)
        training_regrets = regrets
        if args.state_normalize:
            span = regrets.max(-1, keepdims=True)
            training_regrets = regrets / jnp.where(0 < span, span, 1)
        cost = rmrl.regret_cost(training_regrets, args.regret_gap)
        labels = q.argmax(-1)

    def expected(actor, x, cost):
        prob = rmrl.policy_probabilities(model, actor, x)
        return (prob * cost).sum(-1).mean()

    def objective(actor, x, cost, labels):
        if args.criterion == "clone":
            return optax.softmax_cross_entropy_with_integer_labels(
                model.apply(actor[0], x), labels
            ).mean()
        if args.policy != "softmax":
            # Every state in this grid has each action once: exact conditional replay.
            scores = model.apply(actor[0], x)
            rho = jnp.full_like(cost, 1 / model.action_dim)
            return simplex.gap_surrogate(
                scores, jnp.sqrt(cost), rho, transfer=args.policy == "simplex-transfer"
            ).mean()
        return expected(actor, x, cost)

    def batch(key, obs, cost, labels):
        key, sample = jax.random.split(key)
        ids = jax.random.randint(sample, (args.batch_size,), 0, len(obs))
        return key, obs[ids], cost[ids], labels[ids]

    @jax.jit
    def match_first_step(actor, state, key, obs, cost, labels):
        _, x, c, y = batch(key, obs, cost, labels)
        grad = jax.grad(objective)(actor, x, c, y)
        adam_step, _ = opt.update(grad, state, actor)
        fisher = categorical_fisher(lambda p: model.apply(p[0], x), actor)
        direction, solve_error = policy_direction(fisher, grad, args.actor_optimizer)
        adam_length = jnp.sqrt(optax.tree.vdot(adam_step, fisher(adam_step)))
        direction_length = jnp.sqrt(optax.tree.vdot(direction, fisher(direction)))
        return adam_length / direction_length, adam_length, solve_error

    @jax.jit
    def advance(actor, state, key, obs, cost, labels, step_size):
        def step(carry, _):
            actor, state, key = carry
            key, x, c, y = batch(key, obs, cost, labels)
            loss, grad = jax.value_and_grad(objective)(actor, x, c, y)
            solve_error = jnp.nan
            if args.actor_optimizer == "adam":
                delta, state = opt.update(grad, state, actor)
            else:
                fisher = categorical_fisher(lambda p: model.apply(p[0], x), actor)
                direction, solve_error = policy_direction(
                    fisher, grad, args.actor_optimizer
                )
                delta = jax.tree.map(lambda v: -step_size * v, direction)
            return (optax.apply_updates(actor, delta), state, key), jnp.stack(
                (loss, optax.tree.norm(grad), optax.tree.norm(delta), solve_error)
            )

        carry, metrics = jax.lax.scan(
            step, (actor, state, key), None, length=args.chunk
        )
        return carry, metrics.mean(0)

    @jax.jit
    def inspect(actor, state, obs, regret, regret_sq, cost, labels):
        logits = model.apply(actor[0], obs)
        if args.policy == "softmax":
            lp = jax.nn.log_softmax(logits)
            prob = jnp.exp(lp)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
        else:
            prob = simplex.project(logits)
            lp = jnp.log(jnp.where(prob > 0, prob, 1))
            # A zero mass has infinite CE; report a finite, explicitly clipped diagnostic.
            chosen = jnp.take_along_axis(prob, labels[:, None], -1)[:, 0]
            ce = -jnp.log(jnp.maximum(chosen, jnp.finfo(prob.dtype).tiny)).mean()
        greed = prob.argmax(-1)
        linear_grad = jax.grad(expected)(actor, obs, regret)
        squared_grad = jax.grad(expected)(actor, obs, regret_sq)
        linear_norm = optax.tree.norm(linear_grad)
        squared_norm = optax.tree.norm(squared_grad)
        linear_step, _ = opt.update(linear_grad, state, actor)
        squared_step, _ = opt.update(squared_grad, state, actor)
        linear_step_norm = optax.tree.norm(linear_step)
        squared_step_norm = optax.tree.norm(squared_step)
        grad_dot = optax.tree.vdot(linear_grad, squared_grad)
        step_dot = optax.tree.vdot(linear_step, squared_step)
        return {
            "probe/exact_gap": (prob * cost).sum(-1).mean(),
            "probe/linear_regret": (prob * regret).sum(-1).mean(),
            "probe/squared_regret": (prob * regret_sq).sum(-1).mean(),
            (
                "probe/cross_entropy"
                if args.policy == "softmax"
                else "probe/cross_entropy_clipped"
            ): ce,
            "probe/mean_entropy": -(prob * lp).sum(-1).mean(),
            "probe/action_disagreement": (greed != labels).mean(),
            "probe/greedy_label_agreement": (greed == labels).mean(),
            "probe/greedy_right_fraction": (greed == 2).mean(),
            "probe/mean_left_probability": prob[:, 0].mean(),
            "probe/mean_coast_probability": prob[:, 1].mean(),
            "probe/mean_right_probability": prob[:, 2].mean(),
            "probe/linear_grad_norm": linear_norm,
            "probe/squared_grad_norm": squared_norm,
            "probe/linear_adam_step_norm": linear_step_norm,
            "probe/squared_adam_step_norm": squared_step_norm,
            "probe/gradient_cosine": grad_dot
            / jnp.maximum(linear_norm * squared_norm, 1e-30),
            "probe/adam_step_cosine": step_dot
            / jnp.maximum(linear_step_norm * squared_step_norm, 1e-30),
            **activation_stats(model.architecture, actor[0], obs, "actor_0"),
        }, prob

    sample = jax.jit(lambda p, s, k: rmrl.draw(model, p, s, k).action)
    greed = jax.jit(lambda p, s, k: rmrl.greedy(model, p, s))
    fixed_greedy = jax.jit(lambda p, s, k: fixed.apply(p, s).argmax(-1))
    step_size = args.lr
    calibration = {}
    if args.actor_optimizer != "adam":
        step_size, length, error = map(
            float, match_first_step(actor, state, key, obs, cost, labels)
        )
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("first-batch Fisher lengths must be finite and positive")
        calibration["initial_fisher_step_length"] = length
        if args.actor_optimizer == "natural":
            calibration.update(
                fisher_damping=FISHER_DAMPING, initial_fisher_solve_error=error
            )
    with ExitStack() as stack:
        config = {
            **vars(args),
            "actor_parameters": parameter_count(actor),
            "critic_parameters": parameter_count(frozen),
            "actor_step_size": step_size,
            **calibration,
        }
        log = logger(
            stack, args.output, json.loads(json.dumps(config, default=str)), args.wandb
        )
        envs = [
            stack.enter_context(gym.make(ENV_ID)) for _ in range(args.eval_episodes)
        ]
        space = collector.ActionSpace(envs[0].action_space)
        with jax.default_device(cpu):
            critic_row = evaluation(
                envs,
                space,
                partial(fixed_greedy, collector.cpu_snapshot(frozen, cpu)),
                args.eval_seed,
            )
        np.savez_compressed(
            args.output / "fixed-grid.npz",
            obs=states,
            q=np.asarray(q),
            regret=np.asarray(regrets),
            squared_regret=np.asarray(regrets_sq),
        )
        bar = stack.enter_context(
            tqdm(total=args.updates, desc=args.output.name, unit="update")
        )
        warm_seconds = 0.0
        metrics = None
        for update in range(0, args.updates + 1, args.chunk):
            if update % args.eval_every == 0 or update in (
                args.chunk,
                2 * args.chunk,
                args.updates,
            ):
                result, prob = jax.device_get(
                    inspect(actor, state, obs, regrets, regrets_sq, cost, labels)
                )
                row = {"updates": update, **{k: float(v) for k, v in result.items()}}
                row.update({f"eval/critic_{k}": v for k, v in critic_row.items()})
                with jax.default_device(cpu):
                    snapshot = collector.cpu_snapshot(actor, cpu)
                    for label, fn in (("sample", sample), ("actor", greed)):
                        score = evaluation(
                            envs, space, partial(fn, snapshot), args.eval_seed
                        )
                        row.update({f"eval/{label}_{k}": v for k, v in score.items()})
                if metrics is not None:
                    row.update(
                        zip(
                            (
                                "train/loss",
                                "train/actor_grad_norm",
                                "train/actor_step_norm",
                            ),
                            map(float, metrics[:3]),
                        )
                    )
                    if args.actor_optimizer == "natural":
                        row["train/relative_fisher_solve_error"] = float(metrics[3])
                if warm_seconds:
                    row["train/warm_updates_per_s"] = (
                        update - args.chunk
                    ) / warm_seconds
                np.savez_compressed(args.output / f"policy-{update:06}.npz", prob=prob)
                log(row)
                bar.set_postfix(
                    gap=f"{row['probe/exact_gap']:.2g}",
                    score=f"{row['eval/sample_mean_return']:.1f}",
                    refresh=False,
                )
            if update == args.updates:
                break
            start = monotonic()
            (actor, state, key), metrics = advance(
                actor, state, key, obs, cost, labels, step_size
            )
            jax.block_until_ready(metrics)
            if update:
                warm_seconds += monotonic() - start
            bar.update(args.chunk)
        np.savez_compressed(
            args.output / "weights.npz", *jax.device_get(jax.tree.leaves(actor))
        )


if __name__ == "__main__":
    main()
