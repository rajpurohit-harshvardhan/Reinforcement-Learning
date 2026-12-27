"""Play: python -m agents.lunar_lander.play"""
from agents.lunar_lander.task import LunarLander
from common.cli import play_main

if __name__ == "__main__":
    play_main(LunarLander)
