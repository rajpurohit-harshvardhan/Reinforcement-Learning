"""Play: python -m agents.cartpole.play"""
from agents.cartpole.task import Cartpole
from common.cli import play_main

if __name__ == "__main__":
    play_main(Cartpole)
