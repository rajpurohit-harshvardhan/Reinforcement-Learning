"""Blackjack with a single 52-card deck.

Kept from the original project code:
* a player who hits to exactly 21 wins at once, so the dealer cannot tie;
* every reset() reshuffles a full deck, so no cards carry over between rounds.
"""
import gymnasium as gym
from gymnasium.spaces import Discrete, Tuple

from envs.cards import shuffled_deck

VALUES = {"A": 1, "J": 10, "Q": 10, "K": 10, **{str(n): n for n in range(2, 11)}}
STICK, HIT = 0, 1


def hand_value(cards):
    """Return (total, usable_ace). One ace counts as 11 when that does not bust."""
    total = sum(VALUES[face] for _, face in cards)
    if any(face == "A" for _, face in cards) and total + 10 <= 21:
        return total + 10, 1
    return total, 0


class BlackJackEnv(gym.Env):
    """Observation: (player total, dealer's card with ace = 1, usable ace)."""
    metadata = {"render_modes": []}

    def __init__(self):
        self.observation_space = Tuple((Discrete(32), Discrete(11), Discrete(2)))
        self.action_space = Discrete(2)
        self.deck, self.player, self.dealer = [], [], []

    def _obs(self):
        total, usable_ace = hand_value(self.player)
        return total, VALUES[self.dealer[0][1]], usable_ace

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.deck = shuffled_deck(self.np_random)
        self.player = [self.deck.pop(0), self.deck.pop(0)]
        self.dealer = [self.deck.pop(0)]
        return self._obs(), {}

    def step(self, action):
        if action == HIT:
            self.player.append(self.deck.pop(0))
            total, _ = hand_value(self.player)
            reward = 1.0 if total == 21 else -1.0 if total > 21 else 0.0
            return self._obs(), reward, total >= 21, False, {}

        while hand_value(self.dealer)[0] < 17:
            self.dealer.append(self.deck.pop(0))
        player, dealer = hand_value(self.player)[0], hand_value(self.dealer)[0]
        if dealer > 21 or player > dealer:
            reward = 1.0
        else:
            reward = 0.0 if player == dealer else -1.0
        return self._obs(), reward, True, False, {"dealer_total": dealer}
