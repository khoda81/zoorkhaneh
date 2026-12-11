"""Play a Gymnasium environment and record learner-compatible transitions."""

import json
from contextlib import ExitStack
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from numpy.typing import ArrayLike
from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh import replay_io
from zoorkhaneh.collectors.gymnasium import ActionSpace
from zoorkhaneh.collectors.stream import ExperienceStream
from zoorkhaneh.config import CONFIG, parse_config
from zoorkhaneh.engine import replay
from zoorkhaneh.experience import Message, Transition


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
    # Save the recording as an NPZ archive when the window closes.
    output: str | None = None
    # Stream to the trainer's TCP experience address.
    address: str | None = None
    # Maximum environment steps per second.
    fps: PositiveInt | None = None
    # JSON map from key combinations to native actions.
    keys: str | None = None
    # JSON native action for no key press.
    noop: str | None = None

    def __post_init__(self) -> None:
        if self.output is None and self.address is None:
            raise ValueError("specify --output, --address, or both")
        if (self.keys is None) != (self.noop is None):
            raise ValueError("--keys and --noop must be specified together")


def main() -> None:
    args = parse_config(RecordConfig)
    from gymnasium.utils.play import play

    rows: list[
        tuple[np.ndarray, np.int32 | np.ndarray, np.float32, np.bool_, np.ndarray]
    ] = []
    with ExitStack() as stack:
        env = gym.make(args.env, render_mode="rgb_array")
        stack.callback(env.close)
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

        stream = None
        if args.address is not None:
            if not actions.discrete:
                raise ValueError("live recording requires discrete actions")
            stream = stack.enter_context(
                ExperienceStream(
                    args.address, args.env, env.observation_space.shape, actions.dim
                )
            )
            print(f"Streaming experience to {args.address}", flush=True)

        episode_start = True
        total = 0.0

        def record(
            s: np.ndarray | tuple[np.ndarray, dict[str, Any]],
            sn: np.ndarray,
            a: ArrayLike,
            r: SupportsFloat,
            term: bool,
            trunc: bool,
            _: dict[str, Any],
        ) -> None:
            nonlocal episode_start, total
            # Some Gymnasium play versions pass the reset (obs, info) pair.
            if isinstance(s, tuple) and len(s) == 2 and isinstance(s[1], dict):
                s = s[0]
            action = actions.normalize(a)
            reward = float(r)
            done = term or trunc
            if args.output is not None:
                rows.append(
                    (
                        np.array(s, np.float32, copy=True),
                        action,
                        np.float32(reward),
                        np.bool_(not term),
                        np.array(sn, np.float32, copy=True),
                    )
                )
            if stream is not None:
                # The next callback supplies the reset observation after an episode ends.
                if episode_start:
                    stream.send(Message(s))
                stream.send(Message(sn, Transition(action, reward, bool(term))))
                episode_start = done
            total += reward
            if done:
                print(f"return={total:.2f} terminated={term} truncated={trunc}")
                total = 0.0

        print(
            "Use A/D for left/right and W for the LunarLander main engine. "
            "Close the window to finish."
        )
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
    if args.output is None:
        return
    if rows:
        replay_io.save(
            args.output, replay.Batch(*(np.stack(xs) for xs in zip(*rows))), args.env
        )
        print(f"Saved {len(rows)} transitions to {args.output}")
    else:
        print("No transitions recorded; no file written.")


if __name__ == "__main__":
    main()
