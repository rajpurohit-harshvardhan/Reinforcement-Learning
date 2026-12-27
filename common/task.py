"""What an environment has to provide so the shared SARSA loop can train on it."""
from dataclasses import dataclass
from typing import Callable, Tuple


@dataclass(frozen=True)
class Config:
    alpha: float
    gamma: float
    episodes: int
    max_steps: int                      # step cap per episode
    epsilon: Callable[[int], float]     # episode number -> epsilon
    q_shape: Tuple[int, ...]            # state bins followed by the number of actions
    update_every: int = 1               # update Q on every n-th step


class Task:
    """Base class. Subclasses set `name` and `config`, and implement make_env and encode."""

    name: str
    config: Config

    @staticmethod
    def add_arguments(parser):
        """Add environment-specific command line flags."""

    def __init__(self, args=None):
        pass

    def make_env(self, render=False):
        raise NotImplementedError

    def begin_episode(self):
        """Clear anything remembered from the previous episode."""

    def encode(self, env, obs):
        """Turn an observation into a tuple of Q-table indices."""
        raise NotImplementedError

    def reward(self, reward, obs, next_action):
        """Shape the training reward. Reported returns always use the raw reward."""
        return reward

    def guided_action(self):
        """Action for a non-exploratory training step, or None to follow the Q-table."""
        return None

    def override_action(self, action, step, training, rng):
        """Last chance to replace an action, e.g. to launch the ball."""
        return action

    def outcome(self, last_reward, steps, terminated):
        """Label for a finished evaluation episode."""
        return "terminated" if terminated else "step cap"
