"""Train: python -m agents.cartpole.train"""
from agents.cartpole.task import Cartpole
from common.cli import train_main

if __name__ == "__main__":
    train_main(Cartpole)
