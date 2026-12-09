"""Entry point for the mini_an4 fixture ESP2Beats recipe."""

from espnet3.systems.esp2_beats.system import ESP2BeatsSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2BeatsSystem)
