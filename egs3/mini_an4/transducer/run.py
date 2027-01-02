"""Entry point for the mini_an4 fixture transducer recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.transducer.system import TransducerSystem

if __name__ == "__main__":
    launch(TransducerSystem)
