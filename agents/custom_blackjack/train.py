"""Train: python -m agents.custom_blackjack.train"""
from agents.custom_blackjack.task import CustomBlackjack
from common.cli import train_main

if __name__ == "__main__":
    train_main(CustomBlackjack)
