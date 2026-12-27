"""Train: python -m agents.breakout.train"""
from agents.breakout.task import Breakout
from common.cli import train_main

if __name__ == "__main__":
    train_main(Breakout)
