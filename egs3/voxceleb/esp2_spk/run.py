"""Entry point for the VoxCeleb ESP2Spk recipe."""

from espnet3.systems.esp2_spk.system import ESP2SPKSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2SPKSystem)
