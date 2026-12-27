"""Play: python -m agents.breakout.play"""
from agents.breakout.task import Breakout
from common.cli import play_main

if __name__ == "__main__":
    play_main(Breakout)
