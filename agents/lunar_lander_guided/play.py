"""Play: python -m agents.lunar_lander_guided.play"""
from agents.lunar_lander_guided.task import LunarLanderGuided
from common.cli import play_main

if __name__ == "__main__":
    play_main(LunarLanderGuided)
