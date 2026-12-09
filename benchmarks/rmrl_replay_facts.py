"""Check real archive round trips and MountainCar finite-replay identifiability."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np

from zoorkhaneh import collector, replay, replay_io


def observed_graph(batch, gamma=0.99):
    n = len(batch.reward)
    states, ids = np.unique(
        np.concatenate((batch.obs, batch.next_obs)), axis=0, return_inverse=True
    )
    source, dest = ids[:n], ids[n:]
    width = 3  # MountainCar-v0 actions
    support = np.zeros((len(states), width), bool)
    support[source, batch.act] = True
    active = support.any(-1)
    # A sampled deterministic (state, action) must have one successor, reward, and mask.
    edges = np.stack((source, batch.act, dest, batch.reward, batch.bootstrap), axis=-1)
    if len(np.unique(edges, axis=0)) != support.sum():
        raise ValueError("inconsistent outcomes for an exact observation/action")
    q = np.full(support.shape, -np.inf)
    v = np.zeros(len(states))
    for _ in range(2000):
        q[source, batch.act] = batch.reward + gamma * np.where(
            batch.bootstrap, v[dest], 0
        )
        next_v = np.where(active, q.max(-1), 0)
        if np.max(np.abs(next_v - v)) < 1e-10:
            v = next_v
            break
        v = next_v
    # Every missing action can tie for the minimum regret with the same Bellman fit.
    q = np.where(support, q, v[:, None])
    regret = v[:, None] - q
    choose_unseen = np.where(
        (~support).any(-1), (~support).argmax(-1), regret.argmin(-1)
    )
    residual = (
        batch.reward
        + gamma * np.where(batch.bootstrap, v[dest], 0)
        - q[source, batch.act]
    )
    return {
        "observed_states": int(active.sum()),
        "states_with_one_recorded_action": int(np.count_nonzero(support.sum(-1) == 1)),
        "states_with_all_three_actions": int(np.count_nonzero(support.all(-1))),
        "states_where_unseen_action_ties": int(
            np.count_nonzero(active & ~support.all(-1))
        ),
        "max_abs_bellman_residual": float(np.max(np.abs(residual))),
        "max_abs_selected_regret": float(
            np.max(np.abs(regret[active, choose_unseen[active]]))
        ),
    }


def summary(path, verify):
    with np.load(path, allow_pickle=False) as data:
        env_id = data["env_id"].item()
    b = replay_io.load(path, env_id)
    ends = (
        np.flatnonzero(
            ~b.bootstrap[:-1] | np.any(b.next_obs[:-1] != b.obs[1:], axis=-1)
        )
        + 1
    )
    chains = np.split(np.arange(len(b.reward)), ends)
    found = [len(c) for c in chains if not b.bootstrap[c[-1]]]
    result = {
        "environment": env_id,
        "transitions": len(b.reward),
        "terminal_edges": len(found),
        "chains": len(chains),
        "action_counts": np.bincount(b.act).tolist() if b.act.ndim == 1 else None,
        "reward_range": [float(b.reward.min()), float(b.reward.max())],
        "source_min": b.obs.min(axis=0).tolist(),
        "source_max": b.obs.max(axis=0).tolist(),
    }
    if verify:
        with gym.make(env_id) as env:
            dim = (
                collector.ActionSpace(env.action_space).dim
                if b.act.ndim == 1
                else b.act.shape[-1]
            )
        nodes = len(b.reward) + len(chains) + 32
        memory = replay_io.seed(
            np.zeros((8, b.obs.shape[1]), np.float32),
            (nodes + 31) // 32 * 32,
            b,
            action_dim=dim,
            discrete=b.act.ndim == 1,
            device=jax.devices("cpu")[0],
        )
        result["round_trip_exact"] = {
            key: bool(np.array_equal(before, after))
            for key, before, after in zip(b._fields, b, replay_io.export(memory))
        }
    if env_id == "MountainCar-v0":
        result["terminal_chain_lengths"] = found
        result["chance_minibatch_has_terminal"] = (
            1 - (1 - len(found) / len(b.reward)) ** 256
        )
        if len(b.reward) < 30_000:
            result["tabular_support"] = observed_graph(b)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="+")
    parser.add_argument("--round-trip", action="store_true")
    parser.add_argument(
        "--mountain-mask-control",
        type=Path,
        help="write identical MountainCar data with every mask on",
    )
    args = parser.parse_args()
    if args.mountain_mask_control:
        batches = [replay_io.load(p, "MountainCar-v0") for p in args.archive]
        data = replay.Batch(*(np.concatenate(cols) for cols in zip(*batches)))
        np.testing.assert_array_equal(data.reward, -np.ones_like(data.reward))
        replay_io.save(
            args.mountain_mask_control,
            data._replace(bootstrap=np.ones_like(data.bootstrap)),
            "MountainCar-v0",
        )
    else:
        print(
            json.dumps(
                {str(p): summary(p, args.round_trip) for p in args.archive}, indent=2
            )
        )


if __name__ == "__main__":
    main()
