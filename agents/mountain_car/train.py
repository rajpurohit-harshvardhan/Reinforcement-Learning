"""Train: python -m agents.mountain_car.train"""
from agents.mountain_car.task import MountainCar
from common.cli import train_main

if __name__ == "__main__":
    train_main(MountainCar)
