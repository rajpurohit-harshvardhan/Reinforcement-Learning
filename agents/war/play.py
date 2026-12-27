"""Play: python -m agents.war.play"""
from agents.war.task import War
from common.cli import play_main

if __name__ == "__main__":
    play_main(War)
