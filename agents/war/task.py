from common.schedules import Multiplicative
from common.task import Config, Task
from envs import WarEnv


class War(Task):
    name = "war"
    config = Config(
        alpha=0.1, gamma=0.95, episodes=100_000, max_steps=10_000,
        epsilon=Multiplicative(0.9, 0.995, 0.1),
        q_shape=(15, 15, 15, 3, 3),     # index 0 is unused, except for "no card" at the end
    )

    def make_env(self, render=False):
        if render:
            raise SystemExit("The War environment has no graphics.")
        return WarEnv()

    def encode(self, env, obs):
        dealer, highest, lowest, has_equal = obs
        return dealer, highest, lowest, has_equal + 1

    def outcome(self, last_reward, steps, terminated):
        if not terminated:
            return "round cap"
        return "win" if last_reward > 0 else "loss"
