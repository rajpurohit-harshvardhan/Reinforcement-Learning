"""Build the data and recordings for the browser demo in docs/.

Run from the repository root:
    python tools/build_demo.py tables     Q-tables as docs/data/tables.js
    python tools/build_demo.py videos     Breakout and Lunar Lander recordings (needs opencv-python)
    python tools/build_demo.py check      reference games for tools/check_demo.mjs
    python tools/build_demo.py stamp      version codes in docs/index.html; run after changing any .js or .css file
"""
from pathlib import Path
import hashlib
import io
import json
import re
import sys
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from agents.blackjack.task import Blackjack
from agents.cartpole.task import Cartpole
from agents.mountain_car.task import MountainCar
from agents.war.task import War
from common.sarsa import train
from common.schedules import Constant, Linear
from common.storage import MODELS, load_q

DOCS = ROOT / "docs"
TASKS = [Cartpole, MountainCar, Blackjack, War]


def load(task_class):
    return load_q(MODELS / f"{task_class.name}.pkl", task_class.config.q_shape)


def tables():
    out = {}
    for task_class in TASKS:
        q = load(task_class)
        flat = q.reshape(-1, q.shape[-1])
        rows = {}
        for index in np.flatnonzero((flat != 0).any(axis=1)):
            rounded = [float(f"{v:.6g}") for v in flat[index]]
            # keep full precision if rounding would change the chosen action
            rows[int(index)] = rounded if np.argmax(rounded) == np.argmax(flat[index]) else flat[index].tolist()
        out[task_class.name] = {"shape": q.shape, "rows": rows}
    text = "/* Built by tools/build_demo.py from models/ */\nglobalThis.TABLES = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (DOCS / "data" / "tables.js").write_text(text, encoding="utf8", newline="\n")
    print(f"tables.js: {len(text) // 1024} KB")
    stamp()


def stamp():
    """Put a code from each file's content in its link, so browsers never mix old and new files."""
    page = DOCS / "index.html"

    def link(match):
        content = (DOCS / match[2]).read_bytes().replace(b"\r\n", b"\n")
        return f'{match[1]}="{match[2]}?v={hashlib.sha256(content).hexdigest()[:8]}"'

    text = re.sub(r'(src|href)="([\w/]+\.(?:js|css))(?:\?v=\w+)?"', link, page.read_text(encoding="utf8"))
    page.write_text(text, encoding="utf8", newline="\n")
    print("stamped docs/index.html")


class PlainRandom:
    """Tiny random generator that is easy to repeat in JavaScript."""

    def __init__(self, seed):
        self.x = seed

    def integers(self, n):
        self.x = self.x * 48271 % 2147483647
        return self.x % n

    def random(self):
        self.x = self.x * 48271 % 2147483647
        return self.x / 2147483647

    def uniform(self, low, high):       # used by Mountain Car's reset
        return self.random() * 0.2 - 0.6

    def permutation(self, n):
        order = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.integers(i + 1)
            order[i], order[j] = order[j], order[i]
        return order


TRAINING_RUNS = [   # seed, reward, alpha, epsilon
    (1, "step", 0.99, Linear(1.0, 1 / 200)),
    (2, "step", 0.1, Constant(0.1)),
    (3, "position", 0.99, Linear(1.0, 1 / 200)),
    (4, "position", 0.5, Constant(1.0)),
]


def training_run(settings, episodes=400):
    """A short Mountain Car training run, with random numbers that JavaScript can repeat."""
    seed, reward, alpha, epsilon = settings
    rng = PlainRandom(seed)

    class Repeatable(MountainCar):
        config = replace(MountainCar.config, alpha=alpha, epsilon=epsilon)

        def make_env(self, render=False):
            env = super().make_env(render)
            env.unwrapped._np_random = rng
            return env

    with mock.patch("numpy.random.default_rng", return_value=rng), redirect_stdout(io.StringIO()):
        q, returns = train(Repeatable(Namespace(reward=reward)), episodes)
    return {"seed": seed, "reward": reward, "alpha": alpha, "epsilon": [epsilon(i) for i in range(episodes)],
            "steps": (-returns).astype(int).tolist(), "q": q.ravel().tolist()}


def check(games=60):
    pool = ProcessPoolExecutor(len(TRAINING_RUNS))
    training = pool.map(training_run, TRAINING_RUNS)     # runs alongside the games below
    rng = np.random.default_rng(0)
    out = {}
    for task_class, low, high in ((Cartpole, [-0.05] * 4, [0.05] * 4), (MountainCar, [-0.6, 0], [-0.4, 0])):
        task, q, rows = task_class(), load(task_class), []
        env = task.make_env()
        for _ in range(games):
            env.reset()
            start = rng.uniform(low, high)
            env.unwrapped.state = tuple(float(v) for v in start)
            obs = np.array(start, dtype=np.float32)
            for step in range(1, task.config.max_steps + 1):
                obs, _, terminated, truncated, _ = env.step(int(np.argmax(q[task.encode(env, obs)])))
                if terminated or truncated:
                    break
            rows.append({"start": start.tolist(), "steps": step, "end": [float(v) for v in env.unwrapped.state]})
        out[task.name] = rows

    task, q, rows = War(), load(War), []
    for seed in range(1, games + 1):
        env = task.make_env()
        env._np_random = PlainRandom(seed)
        obs, _ = env.reset()
        for step in range(1, task.config.max_steps + 1):
            obs, reward, terminated, _, info = env.step(int(np.argmax(q[task.encode(env, obs)])))
            if terminated:
                break
        rows.append({"seed": seed, "rounds": step, "result": (1 if reward > 0 else -1) if terminated else None,
                     "player": info["player_cards"]})
    out["war"] = rows

    task, q = Blackjack(), load(Blackjack)
    out["blackjack_policy"] = [[p, d, a, int(np.argmax(q[task.encode(None, (p, d, a))]))]
                               for p in range(4, 22) for d in range(1, 11) for a in (0, 1)]
    out["training"] = list(training)
    (ROOT / "tools" / "demo_reference.json").write_text(json.dumps(out), encoding="utf8", newline="\n")
    print("wrote tools/demo_reference.json")


def videos():
    import cv2

    from agents.breakout.task import Breakout
    from agents.lunar_lander.task import LunarLander
    from agents.lunar_lander_guided.task import LunarLanderGuided
    import gymnasium as gym

    def record(task, env_id, path, size, fps, every, seeds, max_steps):
        q = load_q(MODELS / f"{task.name}.pkl", task.config.q_shape)
        env = gym.make(env_id, render_mode="rgb_array")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP90"), fps, size)
        assert writer.isOpened()

        def write():
            frame = cv2.resize(env.render(), size, interpolation=cv2.INTER_NEAREST if "Breakout" in env_id else cv2.INTER_AREA)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        results = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            task.begin_episode()
            obs, _ = env.reset(seed=seed)
            action, total = int(np.argmax(q[task.encode(env, obs)])), 0
            for step in range(max_steps):
                obs, reward, terminated, truncated, _ = env.step(action)
                total += reward
                action = int(np.argmax(q[task.encode(env, obs)]))
                action = task.override_action(action, step, False, rng)
                if step % every == 0 or terminated:
                    write()
                if terminated or truncated:
                    break
            for _ in range(fps):    # hold the last frame for a second
                write()
            results.append((round(float(total)), step + 1, float(reward) == 100))
        writer.release()
        env.close()
        print(path.name, f"{path.stat().st_size // 1024} KB", results, flush=True)

    media = DOCS / "media"
    # Breakout runs at 60 frames per second; every 4th frame at 30 fps plays at double speed.
    record(Breakout(), "BreakoutNoFrameskip-v4", media / "breakout_table.webm", (320, 420), 30, 4, [0], 30_000)
    record(Breakout(Namespace(guided_play=True)), "BreakoutNoFrameskip-v4", media / "breakout_rules.webm", (320, 420), 30, 4, [0], 30_000)
    record(LunarLander(), "LunarLander-v3", media / "lander_report.webm", (480, 320), 25, 2, [1, 2, 3], 1_000)
    record(LunarLanderGuided(), "LunarLander-v3", media / "lander_guided.webm", (480, 320), 25, 2, [1, 2, 3], 1_000)


if __name__ == "__main__":
    commands = {"tables": tables, "check": check, "videos": videos, "stamp": stamp}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
