"""One-at-a-time live Zoorkhaneh MLP pilot. Run from the repository root."""

import argparse
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import gymnasium as gym
import jax
import numpy as np
from zoorkhaneh import actor_io

SEA = "experiments.latent.deepsea:ProbeDeepSea-v0"
TASKS = {
    "mountain": ("MountainCar-v0", -110.0),
    "acro": ("Acrobot-v1", -100.0),
    "sea": (SEA, 0.9),
}
URL = "http://127.0.0.1:10155/policy"


def fetch():
    with urlopen(URL, timeout=5) as response:
        payload = response.read()
    with np.load(io.BytesIO(payload)) as archive:
        version = json.loads(archive["metadata"].item())["version"]
    return version, payload


def evaluate(actor, infer, envs, episode, seed, sea):
    obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)])
    mask = set(range(len(obs)))
    scores = np.zeros(len(obs))
    successes = np.zeros(len(obs), bool)
    key = jax.random.key(seed)
    while mask:
        if not episode:
            key, sub = jax.random.split(key)
        actions = np.asarray(infer(actor, obs, key if episode else sub))
        for i in list(mask):
            obs[i], r, d, t, _ = envs[i].step(int(actions[i]))
            scores[i] += r
            if d or t:
                successes[i] = d and (not sea or 0 < scores[i])
                mask.remove(i)
    return {
        "mean": float(scores.mean()),
        "success": float(successes.mean()),
        "scores": scores.tolist(),
    }


def run(task, mode, root, seed, seconds):
    env_id, threshold = TASKS[task]
    model = (
        "experiments.bellman.mlp_zero" if mode == "zero" else "zoorkhaneh.models.mlp"
    )
    dest = root / f"{task}-{mode}"
    dest.mkdir(parents=True)
    envs = [gym.make(env_id) for _ in range(128 if task == "sea" else 12)]

    def launch(module, args, filename):
        env = {
            **os.environ,
            "PYTHONPATH": os.getcwd(),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
        if task == "sea" and module == "scripts.collect":
            env["PILOT_REPORT_GOALS"] = "1"
        with (dest / filename).open("wb") as log:
            return subprocess.Popen(
                [sys.executable, "-m", module, *args],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )

    def check():
        for proc, log in ((trainer, "trainer.log"), (collector, "collector.log")):
            if proc and proc.poll() is not None:
                raise RuntimeError((dest / log).read_text()[-1600:])

    def score(data):
        file = actor_io.loads(data, jax.devices("cpu")[0])
        if file.env != env_id or file.model.module != model:
            raise RuntimeError("unexpected actor")
        if not all(np.isfinite(v).all() for v in jax.tree.leaves(file.snapshot.actor)):
            raise ValueError("nonfinite weights")
        return evaluate(
            file.snapshot.actor, infer, envs, mode == "episode", 730000, task == "sea"
        )

    trainer = launch(
        "scripts.train",
        f"--capacity 1000000 --batch-size 512 --p 1e-2 --lr 1e-3 --optimizer adam --seed {seed} --device gpu initialization:create-actor --initialization.env {env_id} --initialization.model {model}".split(),
        "trainer.log",
    )
    collector = None
    print(dest, "starting", flush=True)
    try:
        for _ in range(200):
            check()
            try:
                version, initial = fetch()
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("trainer startup")
        file = actor_io.loads(initial, jax.devices("cpu")[0])
        infer = jax.jit(type(file.snapshot.actor).sample_batch)
        initial_score = score(initial)
        (dest / "0.npz").write_bytes(initial)
        history = [dict(seconds=0, updates=version, steps=0, **initial_score)]
        print(dest, "initial", initial_score["mean"], flush=True)
        args = f"--envs 64 --refresh-seconds 1.0 --seed {seed + 10}".split()
        if mode == "episode":
            args.append("--episode-latent")
        collector = launch("scripts.collect", args, "collector.log")
        for _ in range(300):
            check()
            if 0 < fetch()[0]:
                break
            time.sleep(0.2)
        else:
            raise TimeoutError("no updates")
        started = time.monotonic()
        streak = 0
        for sec in range(5, seconds + 1, 5):
            time.sleep(max(0.0, started + sec - time.monotonic()))
            check()
            version, payload = fetch()
            elapsed = time.monotonic() - started
            progress = re.findall(
                rb"Collection:\s*(\d+)step",
                (dest / "collector.log").read_bytes()[-2000:],
            )
            steps = int(progress[-1]) if progress else None
            (dest / f"{sec}.npz").write_bytes(payload)
            metrics = score(payload)
            history.append(
                dict(seconds=elapsed, updates=version, steps=steps, **metrics)
            )
            print(
                dest,
                sec,
                version,
                steps,
                round(metrics["mean"], 5),
                metrics["success"],
                flush=True,
            )
            (dest / "metrics.json").write_text(json.dumps(history) + "\n")
            value = metrics["success"] if task == "sea" else metrics["mean"]
            streak = streak + 1 if threshold <= value else 0
            if 2 <= streak:
                break
    finally:
        # No persistent state in the collector. Ask the trainer to stop at
        # an update boundary even when the collector is still shutting down.
        if collector and collector.poll() is None:
            collector.terminate()
        if trainer.poll() is None:
            trainer.send_signal(signal.SIGINT)
        for proc in (collector, trainer):
            if proc:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
        for e in envs:
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=list(TASKS))
    parser.add_argument("--modes", nargs="+", choices=["zero", "step", "episode"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=int, default=45)
    args = parser.parse_args()
    if args.seconds < 5 or args.seconds % 5:
        parser.error("--seconds must be a positive multiple of five")

    def shutdown(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, shutdown)
    jax.config.update("jax_platforms", "cpu")
    for task in args.tasks:
        modes = ["zero", "step", "episode"] if task == "sea" else ["zero", "step"]
        for mode in args.modes or modes:
            run(task, mode, args.root, args.seed, args.seconds)
