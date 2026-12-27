import math

import gymnasium as gym
import numpy as np

from common.schedules import Exponential
from common.task import Config, Task

VELOCITY_Y = np.linspace(-1.0, 0.6, 21)         # 21 edges give 22 bins
ANGULAR_VELOCITY = np.linspace(-1.1, 1.1, 21)
NOTHING, LEFT, MAIN, RIGHT = 0, 1, 2, 3


def teacher(obs):
    """The hand-written rules from the original choose_actions()."""
    x, y, vx, vy, angle, spin = obs[:6]
    if angle < -0.1:
        return LEFT
    if angle > 0.1:
        return RIGHT
    if not -0.05 <= angle <= 0.05:
        return NOTHING
    if spin < -0.05:
        return LEFT
    if spin > 0.05:
        return RIGHT
    if vy < -0.1:
        return MAIN
    if vy > 0.05:
        return NOTHING
    if -0.01 <= x <= 0.01:
        if vx < 0:
            return LEFT
        if vx > 0.01:
            return RIGHT
        return MAIN if y <= 0.4 else NOTHING
    if x < -0.15:
        return LEFT
    if x > 0.15:
        return RIGHT
    return NOTHING


def formula_reward(reward, obs):
    """Penalise distance, speed and spin (from tanh_new_method.py)."""
    x, y, vx, vy, angle, spin, left_leg, right_leg = obs
    reward += -100 * (math.hypot(x, y) + math.hypot(vx, vy) + abs(spin)) + 10 * (left_leg + right_leg)
    if left_leg == 1 and right_leg == 1:
        gentle = -0.1 <= round(vy, 2) < 0.1 and -0.01 < round(angle, 2) < 0.01 and -0.1 < round(vx, 2) < 0.1
        reward += 100 if gentle else -100
    return reward


def staged_reward(reward, obs):
    """Different penalties at high, middle and low altitude (from tanh_new_method.py)."""
    x, y, vx, vy, angle, spin = obs[:6]
    if y > 0.5:
        reward -= 5 * abs(vx)
    elif y > 0.1:
        reward -= 5 * abs(vx) + 7 * abs(angle)
    else:
        reward += -20 * abs(vy) if vy < -0.1 else 10 * vy
        reward -= (10 if abs(x) > 0.05 else 20) * abs(vx)
    reward -= 10 * abs(angle) + 5 * abs(spin)
    if -0.1 <= x <= 0.1 and -0.05 <= angle <= 0.05 and -0.1 < vy < 0.1:
        reward += 500
    if -0.05 < x < 0.05 and -0.05 < angle < 0.05 and -0.1 < vy < 0.1:
        reward += 1000
    return reward


class LunarLander(Task):
    name = "lunar_lander"
    config = Config(
        alpha=0.1, gamma=0.9, episodes=1_000_000, max_steps=1_000,
        epsilon=Exponential(1.0, 0.001, 0.00002),
        q_shape=(len(VELOCITY_Y) + 1, len(ANGULAR_VELOCITY) + 1, 4),
    )
    rewards = {"formula": formula_reward, "staged": staged_reward}

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--reward", choices=["formula", "staged"], default="formula")
        parser.add_argument("--behaviour", choices=["teacher", "qtable"], default="teacher",
                            help="what picks the non-random training actions; qtable is plain SARSA")

    def __init__(self, args=None):
        self.shape = self.rewards[getattr(args, "reward", "formula")]
        self.use_teacher = getattr(args, "behaviour", "teacher") == "teacher"
        self.obs = None

    def make_env(self, render=False):
        return gym.make("LunarLander-v3", render_mode="human" if render else None)

    def encode(self, env, obs):
        self.obs = [float(v) for v in obs]
        return (np.digitize(math.tanh(obs[3]), VELOCITY_Y, True),
                np.digitize(math.tanh(obs[5]), ANGULAR_VELOCITY, True))

    def guided_action(self):
        return teacher(self.obs) if self.use_teacher else None

    def reward(self, reward, obs, next_action):
        return self.shape(reward, self.obs)

    def outcome(self, last_reward, steps, terminated):
        if not terminated:
            return "step cap"
        return "landed" if last_reward == 100 else "crashed"
