"""Play: python -m agents.custom_blackjack.play"""
from agents.custom_blackjack.task import CustomBlackjack
from common.cli import play_main

if __name__ == "__main__":
    play_main(CustomBlackjack)
