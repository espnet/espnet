"""Entry point for the mini_an4 fixture ESP2LID recipe."""

from espnet3.systems.esp2_lid.system import ESP2LIDSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2LIDSystem)
