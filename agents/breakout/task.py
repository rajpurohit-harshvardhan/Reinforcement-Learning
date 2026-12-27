from bisect import bisect_left

import ale_py
import gymnasium as gym
import numpy as np

from common.schedules import Linear
from common.task import Config, Task

gym.register_envs(ale_py)

# Atari RAM addresses
PADDLE_X, BALL_X, BALL_Y, LIVES, SCORE = 72, 99, 101, 57, (76, 77)

X_BINS = np.linspace(0, 160, 20).tolist()            # paddle and predicted landing position
Y_BINS = np.linspace(0, 170, 20).tolist()
VELOCITY_Y_BINS = np.linspace(-2, 2, 5).tolist()
WALLS = 50, 190
PADDLE_Y = 182
PADDLE_WIDTH = 14
STAY, FIRE, RIGHT, LEFT = 0, 1, 2, 3

STALL_STEPS, STALL_RANDOM_STEPS = 300, 30   # break out of loops in which no brick is hit
GIVE_UP_STEP = 25_000                       # after this, stop moving so the game ends


def predict_landing(ball, velocity):
    """Where the ball will cross the paddle's height, including bounces off the side walls."""
    if velocity[1] <= 0:
        return ball[0]
    left, right = WALLS
    x = ball[0] + velocity[0] * (PADDLE_Y - ball[1]) / velocity[1]
    while not left <= x <= right:
        x = 2 * (left if x < left else right) - x
    return x


class Breakout(Task):
    name = "breakout"
    config = Config(
        # The report gives 1,000 episodes in the text and about 9,000 in Table 9. Only the
        # second lets epsilon reach 0 when it falls by 0.0002 per episode.
        alpha=0.1, gamma=0.9, episodes=9_000, max_steps=30_000, epsilon=Linear(1.0, 0.0002),
        q_shape=(len(X_BINS) + 1, len(X_BINS) + 1, len(Y_BINS) + 1, len(VELOCITY_Y_BINS) + 1, 4),
        update_every=4,
    )

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--behaviour", choices=["teacher", "qtable"], default="teacher",
                            help="what picks the non-random training actions; qtable is plain SARSA")
        parser.add_argument("--guided-play", action="store_true",
                            help="play only: use the hand-written rules instead of the Q-table")

    def __init__(self, args=None):
        self.guided_play = getattr(args, "guided_play", False)
        self.use_teacher = self.guided_play or getattr(args, "behaviour", "teacher") == "teacher"
        self.begin_episode()

    def make_env(self, render=False):
        # The agent reads the RAM, so skip decoding the screen: it takes most of the run time.
        return gym.make("BreakoutNoFrameskip-v4", obs_type="ram", render_mode="human" if render else None)

    def begin_episode(self):
        self.ball = (0.0, 0.0)
        self.lives = 5
        self.score = 0
        self.stalled = self.random_steps = 0

    def encode(self, env, obs):
        ram = env.unwrapped.ale.getRAM()
        previous = self.ball
        self.paddle = int(ram[PADDLE_X])
        self.ball = float(ram[BALL_X]), float(ram[BALL_Y])
        self.velocity = tuple((now - before) / 4 for now, before in zip(self.ball, previous))
        self.landing = predict_landing(self.ball, self.velocity)

        lives = int(ram[LIVES])
        self.life_lost, self.lives = lives != self.lives, lives
        score = tuple(int(ram[address]) for address in SCORE)
        self.scored, self.score = score != self.score, score

        # bisect_left(bins, x) equals np.digitize(x, bins, right=True), but is much faster
        return (bisect_left(X_BINS, self.paddle), bisect_left(X_BINS, self.landing),
                bisect_left(Y_BINS, self.ball[1]), bisect_left(VELOCITY_Y_BINS, self.velocity[1]))

    def guided_action(self):
        """The hand-written rules from the original choose_action()."""
        if not self.use_teacher:
            return None
        if self.ball[1] == 0:
            return FIRE
        if self.velocity[1] <= 0:
            return STAY
        target = self.landing
        if self.ball[1] > 180:
            target = self.ball[0]
        elif self.paddle == 55 and 50 < target < 65:    # paddle is already against the left wall
            return STAY
        if target > self.paddle + PADDLE_WIDTH:
            return RIGHT
        return LEFT if target < self.paddle else STAY

    def reward(self, reward, obs, next_action):
        shaped = -100 if self.life_lost else 10 if reward > 0 else 0
        if self.velocity[1] <= 0:           # the paddle should wait while the ball moves up
            return shaped + (0.01 if next_action == STAY else -1)
        if self.paddle < self.landing < self.paddle + PADDLE_WIDTH and next_action == STAY:
            return shaped + 50
        if self.landing > self.paddle + PADDLE_WIDTH and next_action == RIGHT:
            return shaped + 0.5
        if self.landing < self.paddle and next_action == LEFT:
            return shaped + 0.5
        return shaped - 1

    def override_action(self, action, step, training, rng):
        if self.guided_play and not training:
            action, training = self.guided_action(), True   # same moves as in training, with epsilon 0
        if not training:
            return FIRE if self.life_lost or self.ball == (0.0, 0.0) else action
        self.stalled = 0 if self.scored else self.stalled + 1
        if self.stalled > STALL_STEPS:
            self.stalled, self.random_steps = 0, STALL_RANDOM_STEPS
        if step > GIVE_UP_STEP:
            return STAY
        if self.random_steps > 0:
            self.random_steps -= 1
            return int(rng.integers(4))
        return action

    def outcome(self, last_reward, steps, terminated):
        return "game over" if terminated else "step cap"
