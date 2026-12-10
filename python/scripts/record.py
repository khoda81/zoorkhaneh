"""Play a Gymnasium environment and record learner-compatible transitions."""

import json
from typing import Any, SupportsFloat

from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import CONFIG, parse_config

import gymnasium as gym
import numpy as np
from numpy.typing import ArrayLike
from zoorkhaneh.collectors.gymnasium import ActionSpace
from zoorkhaneh.engine import replay

from zoorkhaneh import replay_io


def controls(
    env_id: str, actions: ActionSpace
) -> tuple[dict[str, int | np.ndarray], int | np.ndarray]:
    """A/D control horizontal force or torque; W fires the lander's main engine."""
    if env_id == "CartPole-v1":
        return {"a": 0, "d": 1}, 0
    if env_id in ("MountainCar-v0", "Acrobot-v1"):
        return {"a": 0, "d": 2}, 1
    if env_id in ("MountainCarContinuous-v0", "Pendulum-v1"):
        return {
            "a": actions.native([-1.0]),
            "d": actions.native([1.0]),
        }, actions.native([0.0])
    if env_id == "LunarLander-v3":
        return {"a": 1, "w": 2, "d": 3}, 0
    if env_id == "LunarLanderContinuous-v3":
        return {
            key: actions.native(a)
            for key, a in {
                "a": [-1.0, -1.0],
                "d": [-1.0, 1.0],
                "w": [1.0, 0.0],
                "wa": [1.0, -1.0],
                "wd": [1.0, 1.0],
            }.items()
        }, actions.native([-1.0, 0.0])
    raise ValueError(
        "no default controls for this environment; specify --keys and --noop"
    )


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class RecordConfig:
    env: str
    output: str
    fps: PositiveInt | None = None
    # JSON map from key combinations to native actions.
    keys: str | None = None
    # JSON native action for no key press.
    noop: str | None = None

    def __post_init__(self):
        if (self.keys is None) != (self.noop is None):
            raise ValueError("--keys and --noop must be specified together")


def main() -> None:
    args = parse_config(RecordConfig)
    from gymnasium.utils.play import play

    env = gym.make(args.env, render_mode="rgb_array")
    rows: list[
        tuple[np.ndarray, np.int32 | np.ndarray, np.float32, np.bool_, np.ndarray]
    ] = []
    total = 0.0
    try:
        actions = ActionSpace(env.action_space)
        if (
            not isinstance(env.observation_space, gym.spaces.Box)
            or len(env.observation_space.shape) != 1
        ):
            raise ValueError("recording requires flat Box observations")
        if args.keys is None:
            mapping, noop = controls(args.env, actions)
        else:

            def native(a: Any) -> int | np.ndarray:
                return (
                    int(a)
                    if actions.discrete
                    else np.asarray(a, dtype=env.action_space.dtype)
                )

            mapping = {k: native(v) for k, v in json.loads(args.keys).items()}
            noop = native(json.loads(args.noop))
        key_actions: dict[tuple[str | int, ...] | str | int, int | np.ndarray] = {
            tuple(k): v for k, v in mapping.items()
        }
        if not env.action_space.contains(noop):
            raise ValueError("invalid noop action")

        def record(
            s: np.ndarray | tuple[np.ndarray, dict[str, Any]],
            sn: np.ndarray,
            a: ArrayLike,
            r: SupportsFloat,
            term: bool,
            trunc: bool,
            _: dict[str, Any],
        ) -> None:
            nonlocal total
            # Some Gymnasium play versions pass the reset (obs, info) pair.
            if isinstance(s, tuple) and len(s) == 2 and isinstance(s[1], dict):
                s = s[0]
            rows.append(
                (
                    np.array(s, np.float32, copy=True),
                    actions.normalize(a),
                    np.float32(r),
                    np.bool_(not term),
                    np.array(sn, np.float32, copy=True),
                )
            )
            total += float(r)
            if term or trunc:
                print(f"return={total:.2f} terminated={term} truncated={trunc}")
                total = 0.0

        print("A/D: left/right, W: main engine (LunarLander). Close window to save.")
        try:
            play(
                env,
                keys_to_action=key_actions,
                noop=noop,
                fps=args.fps,
                callback=record,
            )
        except KeyboardInterrupt:
            pass
    finally:
        env.close()
    if rows:
        replay_io.save(
            args.output, replay.Batch(*(np.stack(xs) for xs in zip(*rows))), args.env
        )
        print(f"Saved {len(rows)} transitions to {args.output}")
    else:
        print("No transitions recorded; no file written.")


if __name__ == "__main__":
    main()
