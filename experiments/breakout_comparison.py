"""Compare Breakout training by hand-written rules with plain SARSA.

Run from the repository root: python experiments/breakout_comparison.py
Q-tables are saved to models/comparison/, results to results/breakout_comparison.jsonl.

Schedules:
  report    epsilon falls by 0.0002 per episode, 9,000 episodes; also scored after 1,000
  script    epsilon falls to 0 over 1,000 episodes, as in the original script

Breakout without frame skipping always plays out the same way, so each evaluation game
starts with 30 random moves. Every policy gets the same openings.
"""
from argparse import ArgumentParser, Namespace
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from agents.breakout.task import FIRE, LEFT, RIGHT, STAY, Breakout
from common.sarsa import train
from common.schedules import Linear
from common.storage import load_q, save_q

GAMES, OPENING_MOVES = 30, 30
SAVE_TO = ROOT / "models" / "comparison"


def play(policy, q=None):
    """Scores of `policy` ("greedy", "rules", "rules+kicks" or "random") over GAMES openings."""
    task = Breakout()
    env = task.make_env()
    scores = []
    for game in range(GAMES):
        rng = np.random.default_rng(1_000 + game)
        task.begin_episode()
        obs, _ = env.reset(seed=game)
        for _ in range(OPENING_MOVES):
            obs, *_ = env.step(int(rng.choice([STAY, RIGHT, LEFT])))
        state, action, score = task.encode(env, obs), FIRE, 0
        for step in range(task.config.max_steps):
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            state = task.encode(env, obs)
            if policy == "greedy":
                action = task.override_action(int(np.argmax(q[state])), step, False, rng)
            elif policy == "random":
                action = int(rng.integers(4))
            else:
                action = task.guided_action()
                if policy == "rules+kicks":
                    action = task.override_action(action, step, True, rng)
            if terminated or truncated:
                break
        scores.append(int(score))
    env.close()
    return scores


def run(job):
    if job["kind"] == "baseline":
        q = load_q(ROOT / "models" / "breakout.pkl", Breakout.config.q_shape) if job["policy"] == "greedy" else None
        return [{**job, "scores": play(job["policy"], q)}]

    task = Breakout(Namespace(behaviour=job["behaviour"]))
    if job["schedule"] == "script":
        task.config = replace(task.config, epsilon=Linear(1.0, 1 / 1_000), episodes=1_000)
    results = []

    def checkpoint(done, q):
        if done in (1_000, 3_000, 5_000, 7_000, 9_000):
            save_q(q, SAVE_TO / f"{job['behaviour']}_{job['schedule']}_seed{job['seed']}_{done}.pkl")
            row = {**job, "episodes": done, "scores": play("greedy", q)}
            results.append(row)
            print("RESULT", json.dumps(row), flush=True)

    _, returns = train(task, seed=job["seed"], on_episode=checkpoint)
    last = returns[-500:]
    results.append({**job, "episodes": len(returns), "training": True, "best": returns.max(),
                    "last_500_median": float(np.median(last)), "last_500_best": last.max(),
                    "training_games_400": int((returns >= 400).sum())})
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    jobs = [{"kind": "baseline", "policy": p} for p in ("greedy", "rules", "rules+kicks", "random")]
    jobs += [{"kind": "train", "schedule": schedule, "behaviour": behaviour, "seed": seed}
             for schedule in ("script", "report") for behaviour in ("qtable", "teacher")
             for seed in range(args.seeds)]
    with Pool(args.processes) as pool, open(ROOT / "results" / "breakout_comparison.jsonl", "w") as f:
        for rows in pool.imap_unordered(run, jobs, chunksize=1):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
