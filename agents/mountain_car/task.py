import gymnasium as gym
import numpy as np

from common.schedules import Linear
from common.task import Config, Task

POSITION = np.linspace(-1.2, 0.6, 20)
VELOCITY = np.linspace(-0.07, 0.07, 20)


class MountainCar(Task):
    name = "mountain_car"
    config = Config(
        alpha=0.99, gamma=0.99, episodes=10_000, max_steps=1_000, epsilon=Linear(1.0, 0.0002),
        q_shape=(len(POSITION), len(VELOCITY), 3),
    )

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--reward", choices=["step", "position"], default="step",
                            help="step: -1 per step, as in the report; position: the original script's reward")

    def __init__(self, args=None):
        self.position_reward = getattr(args, "reward", "step") == "position"

    def make_env(self, render=False):
        # Gymnasium stops at 200 steps by default. The project let episodes run to a return of -1000.
        return gym.make("MountainCar-v0", render_mode="human" if render else None,
                        max_episode_steps=self.config.max_steps)

    def encode(self, env, obs):
        return np.digitize(obs[0], POSITION[:-1]), np.digitize(obs[1], VELOCITY[:-1])

    def reward(self, reward, obs, next_action):
        return int(obs[0] * 10) / 10 if self.position_reward else reward

    def outcome(self, last_reward, steps, terminated):
        return "reached the top" if terminated else "step cap"
