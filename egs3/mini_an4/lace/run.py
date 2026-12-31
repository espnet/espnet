"""Entry point for the mini_an4 fixture LACE recipe."""

from espnet3.systems.lace.system import LACESystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(LACESystem)
