"""Train: python -m agents.war.train"""
from agents.war.task import War
from common.cli import train_main

if __name__ == "__main__":
    train_main(War)
