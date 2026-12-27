"""Train: python -m agents.lunar_lander_guided.train"""
from agents.lunar_lander_guided.task import LunarLanderGuided
from common.cli import train_main

if __name__ == "__main__":
    train_main(LunarLanderGuided)
