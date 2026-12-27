"""Deck shared by the card games. A card is a (suit, face) tuple."""
SUITS = ["Hearts", "Diamonds", "Spades", "Clubs"]
FACES = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A", "J", "Q", "K"]


def shuffled_deck(rng):
    deck = [(suit, face) for face in FACES for suit in SUITS]
    return [deck[i] for i in rng.permutation(len(deck))]
