"""Play: python -m agents.blackjack.play"""
from agents.blackjack.task import Blackjack
from common.cli import play_main

if __name__ == "__main__":
    play_main(Blackjack)
