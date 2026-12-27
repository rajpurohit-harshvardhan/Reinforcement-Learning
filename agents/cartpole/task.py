import math

import gymnasium as gym
import numpy as np

from common.schedules import Constant
from common.task import Config, Task

ANGLE = np.linspace(-12, 12, 22)        # degrees
ANGULAR_VELOCITY = np.linspace(-4, 4, 22)
POSITION = np.linspace(-4, 4, 10)       # 22 x 22 x 10 x 2 = 9,680, the size in the report's Table 9


class Cartpole(Task):
    name = "cartpole"
    config = Config(
        alpha=0.082, gamma=0.99, episodes=100_000, max_steps=500, epsilon=Constant(0.1),
        q_shape=(len(ANGLE) + 1, len(ANGULAR_VELOCITY) + 1, len(POSITION) + 1, 2),
    )

    def make_env(self, render=False):
        return gym.make("CartPole-v1", render_mode="human" if render else None)

    def encode(self, env, obs):
        position, _, angle, angular_velocity = obs
        return (np.digitize(math.degrees(angle), ANGLE),
                np.digitize(angular_velocity, ANGULAR_VELOCITY),
                np.digitize(position, POSITION))

    def outcome(self, last_reward, steps, terminated):
        return "fell" if terminated else "balanced to the end"
