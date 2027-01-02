"""Entry point for the mini_an4 fixture ESP2SLU recipe."""

from espnet3.systems.esp2_slu.system import ESP2SLUSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2SLUSystem)
