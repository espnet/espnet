"""Entry point for the Mini AN4 kNN-VC recipe."""

from espnet3.systems.knnvc.system import KNNVCSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(KNNVCSystem)
