"""Lunar Lander with a more informative state. This is not the report's setup.

The report's agent sees only vertical and angular velocity, so it can't tell where the pad is,
which way it is tilted or whether it has touched down. Here the state is the turn and the
braking still needed, plus leg contact. The two formulas come from the heuristic controller
in Gymnasium's LunarLander source. The agent learns what to do with them by plain SARSA,
from the environment's own reward.
"""
import numpy as np

from agents.lunar_lander.task import LunarLander
from common.schedules import Linear
from common.task import Config

TURN_NEEDED = np.array([-0.4, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2, 0.4])
BRAKING_NEEDED = np.array([-0.3, -0.15, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4])


def turn_and_braking_needed(obs):
    x, y, vx, vy, angle, spin, left_leg, right_leg = obs
    if left_leg or right_leg:
        return 0.0, -0.5 * vy
    target_angle = min(max(0.5 * x + vx, -0.4), 0.4)    # lean towards the pad
    target_height = 0.55 * abs(x)                       # come down as it gets closer
    return 0.5 * (target_angle - angle) - spin, 0.5 * (target_height - y) - 0.5 * vy


class LunarLanderGuided(LunarLander):
    name = "lunar_lander_guided"
    config = Config(
        alpha=0.1, gamma=0.99, episodes=10_000, max_steps=1_000,
        epsilon=Linear(1.0, 1 / 7_000, 0.01),
        q_shape=(len(TURN_NEEDED) + 1, len(BRAKING_NEEDED) + 1, 2, 4),
    )

    @staticmethod
    def add_arguments(parser):
        pass

    def __init__(self, args=None):
        pass

    def encode(self, env, obs):
        obs = [float(v) for v in obs]
        turn, braking = turn_and_braking_needed(obs)
        return int(np.digitize(turn, TURN_NEEDED)), int(np.digitize(braking, BRAKING_NEEDED)), int(obs[6] or obs[7])

    def guided_action(self):
        return None

    def reward(self, reward, obs, next_action):
        return reward
