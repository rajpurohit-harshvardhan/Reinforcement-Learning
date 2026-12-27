"""Modified War: the dealer shows a card and the player chooses how to answer it.

Actions: 0 = play highest card, 1 = play lowest card, 2 = play a card equal to the dealer's.
Equal values start a war: both sides stake two more cards plus one random card to compare.
"""
import gymnasium as gym
from gymnasium.spaces import Discrete, Tuple

from envs.cards import shuffled_deck

VALUES = {"J": 11, "Q": 12, "K": 13, "A": 14, **{str(n): n for n in range(2, 11)}}
HIGHEST, LOWEST, EQUAL = 0, 1, 2
INVALID_MOVE = -2
MAX_WAR_DEPTH = 10


def value(card):
    return VALUES[card[1]]


class WarEnv(gym.Env):
    """Observation: (dealer's card, player's highest, player's lowest, has an equal card)."""
    metadata = {"render_modes": []}

    def __init__(self):
        # 0 stands for "no card", which only appears once the game is over.
        self.observation_space = Tuple((Discrete(15), Discrete(15), Discrete(15), Discrete(2)))
        self.action_space = Discrete(3)
        self.player, self.dealer, self.shown = [], [], None

    def _equal_index(self):
        """Index of the last card matching the dealer's, or None.

        The original code used 0 for "none", so a match at index 0 was missed.
        """
        if self.shown is None:
            return None
        matches = [i for i, card in enumerate(self.player) if value(card) == value(self.shown)]
        return matches[-1] if matches else None

    def _obs(self):
        hand = [value(card) for card in self.player]
        return (value(self.shown) if self.shown else 0, max(hand, default=0),
                min(hand, default=0), int(self._equal_index() is not None))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        deck = shuffled_deck(self.np_random)
        self.player, self.dealer = deck[::2], deck[1::2]
        self.shown = self.dealer.pop()
        return self._obs(), {}

    def _war(self, stake, depth=0):
        if depth > MAX_WAR_DEPTH:
            return 0
        if len(self.dealer) < 3:            # the side that cannot stake loses everything
            self.player += self.dealer + stake
            self.dealer = []
            return 0
        if len(self.player) < 3:
            self.dealer += self.player + stake
            self.player = []
            return 0

        dealer_card = self.dealer.pop(self.np_random.integers(len(self.dealer)))
        player_card = self.player.pop(self.np_random.integers(len(self.player)))
        stake += [self.dealer.pop(0), self.dealer.pop(0), dealer_card,
                  self.player.pop(0), self.player.pop(0), player_card]
        if value(dealer_card) == value(player_card):
            return self._war(stake, depth + 1)
        if value(dealer_card) > value(player_card):
            self.dealer += stake
            return -5
        self.player += stake
        return 5

    def _play(self, index):
        ours, theirs = value(self.player[index]), value(self.shown)
        if theirs > ours:
            self.dealer += [self.shown, self.player.pop(index)]
            return -1
        if theirs < ours:                   # the winning card goes back to the player's hand
            self.player.append(self.shown)
            return 1
        return self._war([self.shown, self.player.pop(index)])

    def step(self, action):
        hand = [value(card) for card in self.player]
        if action == HIGHEST:
            index = hand.index(max(hand))
        elif action == LOWEST:
            index = hand.index(min(hand))
        elif action == EQUAL:
            index = self._equal_index()
        else:
            raise ValueError(f"Invalid action {action}. Allowed actions are 0, 1 and 2.")

        if index is None:
            reward = INVALID_MOVE           # nothing moves; the same card stays on the table
        else:
            reward = self._play(index)
            self.shown = self.dealer.pop() if self.dealer else None

        terminated = not self.player or not self.dealer
        if terminated:
            reward = 10 if not self.dealer else -10
        info = {"player_cards": len(self.player), "dealer_cards": len(self.dealer)}
        return self._obs(), reward, terminated, False, info
