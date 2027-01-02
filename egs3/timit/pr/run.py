"""Entry point for the TIMIT phone recognition recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.pr.system import PRSystem

if __name__ == "__main__":
    launch(PRSystem)
