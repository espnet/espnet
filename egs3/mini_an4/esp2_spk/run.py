"""Entry point for the mini_an4 fixture ESP2Spk recipe."""

from espnet3.systems.esp2_spk.system import ESP2SPKSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2SPKSystem)
