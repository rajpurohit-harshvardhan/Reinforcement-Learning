from agents.blackjack.task import Blackjack
from envs import BlackJackEnv


class CustomBlackjack(Blackjack):
    """Same agent and settings as Blackjack, on the project's own environment."""
    name = "custom_blackjack"

    def make_env(self, render=False):
        if render:
            raise SystemExit("The custom Blackjack environment has no graphics.")
        return BlackJackEnv()
