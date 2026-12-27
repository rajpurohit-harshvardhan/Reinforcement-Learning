"""Command line entry points shared by every agents/<env>/train.py and play.py."""
import argparse

from common import sarsa
from common.plotting import plot_returns
from common.storage import MODELS, RESULTS, check_writable, load_q, save_q


def train_main(task_class):
    parser = argparse.ArgumentParser(description=f"Train the {task_class.name} agent with SARSA.")
    parser.add_argument("--episodes", type=int, help="default: the report's value")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--render", action="store_true", help="show the game while training (slow)")
    parser.add_argument("--output", default=MODELS / f"{task_class.name}.pkl", help="where to save the Q-table")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing Q-table")
    parser.add_argument("--plot", default=RESULTS / f"{task_class.name}.png", help="where to save the learning curve")
    task_class.add_arguments(parser)
    args = parser.parse_args()

    check_writable(args.output, args.overwrite)     # before training, not after
    task = task_class(args)
    q, returns = sarsa.train(task, args.episodes, args.seed, args.render)
    save_q(q, args.output)
    plot_returns(returns, args.plot, f"{task.name}: training return")
    print(f"Saved Q-table to {args.output}\nSaved learning curve to {args.plot}")


def play_main(task_class):
    parser = argparse.ArgumentParser(description=f"Play {task_class.name} greedily from a saved Q-table.")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--model", default=MODELS / f"{task_class.name}.pkl")
    task_class.add_arguments(parser)
    args = parser.parse_args()

    task = task_class(args)
    q = load_q(args.model, task.config.q_shape)
    returns, lengths, outcomes = sarsa.evaluate(task, q, args.episodes, args.seed, args.render)
    print(f"{args.episodes} episodes: mean return {returns.mean():.2f} "
          f"(min {returns.min():.0f}, max {returns.max():.0f}), mean length {lengths.mean():.0f}")
    for label, count in outcomes.most_common():
        print(f"  {label}: {count} ({100 * count / args.episodes:.1f}%)")
