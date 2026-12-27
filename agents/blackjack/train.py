"""Train: python -m agents.blackjack.train"""
from agents.blackjack.task import Blackjack
from common.cli import train_main

if __name__ == "__main__":
    train_main(Blackjack)
