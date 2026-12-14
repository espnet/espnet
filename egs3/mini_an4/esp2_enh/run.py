"""Entry point for the mini_an4 fixture ESP2Enh recipe."""

from espnet3.systems.esp2_enh.system import ESP2EnhSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2EnhSystem)
