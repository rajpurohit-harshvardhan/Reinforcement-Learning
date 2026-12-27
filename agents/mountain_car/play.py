"""Play: python -m agents.mountain_car.play"""
from agents.mountain_car.task import MountainCar
from common.cli import play_main

if __name__ == "__main__":
    play_main(MountainCar)
