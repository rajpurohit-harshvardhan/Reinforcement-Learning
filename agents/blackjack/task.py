import gymnasium as gym
import numpy as np

from common.schedules import Linear
from common.task import Config, Task

PLAYER = np.linspace(4, 30, 27)
DEALER = np.linspace(2, 11, 10)     # an ace is reported as 1, so it shares a bin with 2


class Blackjack(Task):
    name = "blackjack"
    config = Config(
        alpha=0.001, gamma=0.001, episodes=100_000, max_steps=1_000, epsilon=Linear(1.0, 1 / 100_000),
        q_shape=(len(PLAYER) + 1, len(DEALER) + 1, 2, 2),
    )

    def make_env(self, render=False):
        return gym.make("Blackjack-v1", render_mode="human" if render else None)

    def encode(self, env, obs):
        player, dealer, usable_ace = obs
        return np.digitize(player, PLAYER, True), np.digitize(dealer, DEALER, True), int(usable_ace)

    def outcome(self, last_reward, steps, terminated):
        return "win" if last_reward > 0 else "loss" if last_reward < 0 else "tie"
