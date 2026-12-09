"""Generate controlled fixed replay and run BC or conventional DQN controls."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm.auto import tqdm

from benchmarks.rmrl_dynamics import evaluation, logger
from zoorkhaneh import collector, replay, replay_io, rmrl
from zoorkhaneh.train import add_network_arguments, network_configuration


def controller(env):
    match env.spec.id:
        case "CartPole-v1":
            return lambda s: int(0 < s @ np.array([0.1, 0.2, 1.0, 0.4]))
        case "MountainCar-v0":
            return lambda s: 2 if 0 < s[1] else 0
        case "MountainCarContinuous-v0":
            return lambda s: np.array([1.0 if 0 < s[1] else -1.0])
        case "Acrobot-v1":
            # Torque in the direction of elbow motion to add mechanical energy.
            return lambda s: 2 if 0 < s[5] else 0
        case "Pendulum-v1":

            def pendulum(s):
                cosine, sine, velocity = s
                angle = np.arctan2(sine, cosine)
                if abs(angle) < 0.55 and abs(velocity) < 2.5:
                    torque = -12.0 * angle - 2.5 * velocity
                else:
                    deficit = 15 * (1 - cosine) - velocity**2 / 2
                    torque = 0.8 * deficit * np.copysign(1, velocity)
                return np.array([np.clip(torque, -2, 2)])

            return pendulum
        case "LunarLander-v3" | "LunarLanderContinuous-v3":
            from gymnasium.envs.box2d.lunar_lander import heuristic

            return partial(heuristic, env.unwrapped)
        case "BipedalWalker-v3":
            from gymnasium.envs.box2d.bipedal_walker import BipedalWalkerHeuristics

            return BipedalWalkerHeuristics().step_heuristic
        case "Reacher-v5":

            def reacher(s):
                a, b = np.arctan2(s[2:4], s[:2])
                distal = 0.11 * np.array([-np.sin(a + b), np.cos(a + b)])
                proximal = 0.10 * np.array([-np.sin(a), np.cos(a)])
                jac = np.stack((proximal + distal, distal), axis=1)
                return np.clip(-12 * jac.T @ s[-2:] - 0.08 * s[6:8], -0.5, 0.5)

            return reacher
        case _:
            raise ValueError(f"no hand-coded policy for {env.spec.id}")


def collect(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    with gym.make(args.env) as env:
        actions = collector.ActionSpace(env.action_space)
        for label, base, n, store in (
            ("eval", 100000, 20, False),
            ("clean", 1000, args.episodes, True),
            ("mixed", 2000, args.episodes, True),
        ):
            rows, summary = [], []
            for episode in tqdm(range(n), desc=f"{args.env} {label}", unit="episode"):
                policy = controller(env)
                s, _ = env.reset(seed=base + args.seed + episode)
                total = 0.0
                length = 0
                while True:
                    a = actions.normalize(policy(s))
                    if label == "mixed" and rng.random() < args.epsilon:
                        a = actions.random(rng, 1)[0]
                    sn, r, term, trunc, _ = env.step(actions.native(a))
                    if store:
                        rows.append(
                            (
                                s.astype(np.float32),
                                a,
                                np.float32(r),
                                not term,
                                sn.astype(np.float32),
                            )
                        )
                    total += float(r)
                    length += 1
                    s = sn
                    if term or trunc:
                        summary.append(
                            {
                                "return_": total,
                                "length": length,
                                "terminated": bool(term),
                                "truncated": bool(trunc),
                            }
                        )
                        break
            (args.output / f"{label}.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            if rows:
                batch = replay.Batch(*(np.stack(col) for col in zip(*rows)))
                replay_io.save(args.output / f"{label}.npz", batch, args.env)


def imitation_loss(model, actor, obs, act):
    if model.discrete:
        logits = model.apply(actor[0], obs)
        return optax.softmax_cross_entropy_with_integer_labels(logits, act).mean()
    loss = 0.0
    labels = jnp.minimum(
        ((act + 1) * (model.bins / 2)).astype(jnp.int32), model.bins - 1
    )
    for i, net in enumerate(actor):
        logits = model.apply(net, jnp.concatenate((obs, act[:, :i]), axis=-1))
        loss += optax.softmax_cross_entropy_with_integer_labels(
            logits, labels[:, i]
        ).mean()
    return loss


def mountain_grid(path: Path, side: int) -> None:
    """Use every action at a Cartesian grid of nonterminal MountainCar observations."""
    from gymnasium.envs.classic_control.mountain_car import MountainCarEnv

    with gym.make("MountainCar-v0") as env:
        core = env.unwrapped
        assert isinstance(core, MountainCarEnv)
        actions = collector.ActionSpace(env.action_space)
        env.reset(seed=0)
        positions = np.linspace(
            core.min_position, core.goal_position, side, endpoint=False
        )
        velocities = np.linspace(-core.max_speed, core.max_speed, side)
        rows = []
        for pos in tqdm(positions, desc="MountainCar grid", unit="position"):
            for velocity in velocities:
                for act in range(actions.dim):
                    core.state = (pos, velocity)
                    successor, reward, terminated, _, _ = core.step(act)
                    rows.append(
                        (
                            np.asarray((pos, velocity), np.float32),
                            np.int32(act),
                            np.float32(reward),
                            not terminated,
                            successor,
                        )
                    )
        data = replay.Batch(*(np.stack(col) for col in zip(*rows)))
        replay_io.save(path, data, "MountainCar-v0")


def train(args: argparse.Namespace) -> None:
    with ExitStack() as stack:
        envs = [
            stack.enter_context(gym.make(args.env)) for _ in range(args.eval_episodes)
        ]
        actions = collector.ActionSpace(envs[0].action_space)
        observation_shape = envs[0].observation_space.shape
        assert observation_shape is not None
        model = rmrl.Model(
            observation_shape[0],
            actions.dim,
            actions.discrete,
            **network_configuration(args),
        )
        cpu = jax.devices("cpu")[0]
        device = jax.devices(args.device)[0]
        data = [replay_io.load(p, args.env) for p in args.replay]
        data = replay.Batch(*(np.concatenate(cols) for cols in zip(*data)))
        if args.leave_out is not None:
            ends = (
                np.flatnonzero(
                    ~data.bootstrap[:-1]
                    | np.any(data.next_obs[:-1] != data.obs[1:], axis=-1)
                )
                + 1
            )
            heldout = np.split(np.arange(len(data.reward)), ends)[args.leave_out]
            kept = np.ones(len(data.reward), bool)
            kept[heldout] = False
            validation = jax.device_put(
                replay.Batch(*(x[heldout] for x in data)), device
            )
            data = replay.Batch(*(x[kept] for x in data))
        memory = jax.device_put(data, device)
        optim = optax.adam(args.lr)
        with jax.default_device(device):
            key, init = jax.random.split(jax.random.key(args.seed))
            params = rmrl.init(model, init)
            params = params.actor if args.method == "bc" else params.feature
            opt = optim.init(params)

        def loss(params, target, b):
            if args.method == "bc":
                return imitation_loss(model, params, b.obs, b.act)
            next_v = model.apply(target, b.next_obs).max(-1)
            q = jnp.take_along_axis(model.apply(params, b.obs), b.act[:, None], -1)[
                :, 0
            ]
            td_target = b.reward + args.gamma * jnp.where(b.bootstrap, next_v, 0.0)
            return optax.huber_loss(q, td_target).mean()

        @jax.jit
        def step_block(params, opt, target, key, data):
            def step(carry, _):
                params, opt, key = carry
                key, draw = jax.random.split(key)
                ids = jax.random.randint(draw, (args.batch_size,), 0, len(data.reward))
                b = replay.Batch(*(x[ids] for x in data))
                value, grad = jax.value_and_grad(loss)(params, target, b)
                delta, opt = optim.update(grad, opt, params)
                return (optax.apply_updates(params, delta), opt, key), value

            (params, opt, key), loss_values = jax.lax.scan(
                step, (params, opt, key), None, length=args.chunk
            )
            return params, opt, key, loss_values.mean()

        sample = jax.jit(lambda p, s, k: rmrl.draw(model, p, s, k).action)
        greedy = jax.jit(
            lambda p, s, k: (
                rmrl.greedy(model, p, s)
                if args.method == "bc"
                else model.apply(p, s).argmax(-1)
            )
        )
        log = logger(
            stack,
            args.output,
            json.loads(json.dumps(vars(args), default=str)),
            args.wandb,
        )
        bar = stack.enter_context(
            tqdm(total=args.updates, desc=args.env + " " + args.method, unit="update")
        )
        # A hard target is conventional DQN only. The RMRL learner has no target network.
        target = params
        for n in range(args.chunk, args.updates + 1, args.chunk):
            params, opt, key, value = step_block(params, opt, target, key, memory)
            if n % args.target_every == 0:
                target = params
            bar.update(args.chunk)
            if n % args.eval_every and n != args.updates:
                continue
            row = {"updates": n, "train/loss": float(value)}
            snapshot = collector.cpu_snapshot(params, cpu)
            with jax.default_device(cpu):
                policies = [("actor", greedy)]
                if args.method == "bc":
                    policies.append(("sample", sample))
                for label, fn in policies:
                    result = evaluation(
                        envs, actions, partial(fn, snapshot), args.eval_seed
                    )
                    row.update({f"eval/{label}_{k}": v for k, v in result.items()})
            if args.leave_out is not None:
                row["validation/loss"] = float(loss(params, target, validation))
                row["validation/accuracy"] = float(
                    jnp.mean(greedy(params, validation.obs, key) == validation.act)
                )
            log(row)
            bar.set_postfix(return_=round(row["eval/actor_mean_return"], 2))
        np.savez_compressed(
            args.output / "weights.npz", *jax.device_get(jax.tree.leaves(params))
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="method", required=True)
    generate = subs.add_parser("collect")
    generate.add_argument("--episodes", type=int, default=64)
    generate.add_argument("--epsilon", type=float, default=0.15)
    grid = subs.add_parser("mountain-grid")
    grid.add_argument("--side", type=int, default=64)
    grid.add_argument("--output", type=Path, required=True)
    for name in ("bc", "dqn"):
        fit = subs.add_parser(name)
        add_network_arguments(fit)
        fit.add_argument("--replay", type=Path, action="append", required=True)
        fit.add_argument("--updates", type=int, default=4096 if name == "bc" else 32768)
        fit.add_argument("--chunk", type=int, default=64)
        fit.add_argument("--batch-size", type=int, default=256)
        fit.add_argument("--lr", type=float, default=0.003 if name == "bc" else 0.001)
        fit.add_argument("--gamma", type=float, default=0.99)
        fit.add_argument("--target-every", type=int, default=512)
        fit.add_argument(
            "--eval-every", type=int, default=1024 if name == "bc" else 8192
        )
        fit.add_argument("--eval-episodes", type=int, default=10)
        fit.add_argument("--eval-seed", type=int, default=100000)
        fit.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
        fit.add_argument("--wandb", action="store_true")
        fit.add_argument(
            "--leave-out",
            type=int,
            help="withhold one inferred discrete episode by index",
        )
    for sub in (generate, subs.choices["bc"], subs.choices["dqn"]):
        sub.add_argument("--env", required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.method == "mountain-grid":
        mountain_grid(args.output, args.side)
    elif args.method == "collect":
        collect(args)
    else:
        if any(
            n % args.chunk for n in (args.updates, args.eval_every, args.target_every)
        ):
            parser.error("budgets must divide into full chunks")
        train(args)


if __name__ == "__main__":
    main()
