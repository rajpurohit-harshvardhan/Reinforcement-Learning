"""Train: python -m agents.lunar_lander.train"""
from agents.lunar_lander.task import LunarLander
from common.cli import train_main

if __name__ == "__main__":
    train_main(LunarLander)
