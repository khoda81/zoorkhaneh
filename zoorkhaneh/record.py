"""Play a Gymnasium environment and record learner-compatible transitions."""
import argparse
import json

import gymnasium as gym
import numpy as np

from . import replay, replay_io
from .collector import ActionSpace


def controls(env_id, actions):
    """A/D control horizontal force or torque; W fires the lander's main engine."""
    if env_id == "CartPole-v1":
        return {"a": 0, "d": 1}, 0
    if env_id in ("MountainCar-v0", "Acrobot-v1"):
        return {"a": 0, "d": 2}, 1
    if env_id in ("MountainCarContinuous-v0", "Pendulum-v1"):
        return {"a": actions.native([-1.]), "d": actions.native([1.])}, actions.native([0.])
    if env_id == "LunarLander-v3":
        return {"a": 1, "w": 2, "d": 3}, 0
    if env_id == "LunarLanderContinuous-v3":
        return {key: actions.native(a) for key, a in {
            "a": [-1., -1.], "d": [-1., 1.], "w": [1., 0.],
            "wa": [1., -1.], "wd": [1., 1.],
        }.items()}, actions.native([-1., 0.])
    raise ValueError("no default controls for this environment; specify --keys and --noop")


def normalize(actions, a):
    if actions.discrete:
        return np.int32(a)
    return np.clip(2 * (np.asarray(a) - actions.low) / (actions.high - actions.low) - 1,
                   -1, 1).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fps", type=int)
    p.add_argument("--keys", help='JSON map from key combinations to native actions')
    p.add_argument("--noop", help="JSON native action for no key press")
    args = p.parse_args()
    if (args.keys is None) != (args.noop is None):
        p.error("--keys and --noop must be specified together")
    from gymnasium.utils.play import play

    env = gym.make(args.env, render_mode="rgb_array")
    rows = []
    total = 0.
    try:
        actions = ActionSpace.from_env(env)
        if not isinstance(env.observation_space, gym.spaces.Box) or len(env.observation_space.shape) != 1:
            raise ValueError("recording requires flat Box observations")
        if args.keys is None:
            mapping, noop = controls(args.env, actions)
        else:
            def native(a):
                return int(a) if actions.discrete else np.asarray(a, dtype=env.action_space.dtype)
            mapping = {tuple(k): native(v) for k, v in json.loads(args.keys).items()}
            noop = native(json.loads(args.noop))
        mapping = {tuple(k): v for k, v in mapping.items()}
        if not env.action_space.contains(noop):
            raise ValueError("invalid noop action")

        def record(s, sn, a, r, term, trunc, info):
            nonlocal total
            # Some Gymnasium play versions pass the reset (obs, info) pair.
            if isinstance(s, tuple) and len(s) == 2 and isinstance(s[1], dict):
                s = s[0]
            rows.append(replay.Batch(np.array(s, np.float32, copy=True), normalize(actions, a),
                                     np.float32(r), np.bool_(not term),
                                     np.array(sn, np.float32, copy=True)))
            total += r
            if term or trunc:
                print(f"return={total:.2f} terminated={term} truncated={trunc}")
                total = 0.

        print("A/D: left/right, W: main engine (LunarLander). Close window to save.")
        try:
            play(env, keys_to_action=mapping, noop=noop, fps=args.fps, callback=record)
        except KeyboardInterrupt:
            pass
    finally:
        env.close()
    if rows:
        replay_io.save(args.output, replay.Batch(*(np.stack(xs) for xs in zip(*rows))), args.env)
        print(f"Saved {len(rows)} transitions to {args.output}")
    else:
        print("No transitions recorded; no file written.")


if __name__ == "__main__":
    main()
