"""Entry point for the mini_an4 fixture ESP2CLS recipe."""

from espnet3.systems.esp2_cls.system import ESP2CLSSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2CLSSystem)
