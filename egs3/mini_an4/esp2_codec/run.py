"""Entry point for the mini_an4 fixture ESP2Codec recipe."""

from espnet3.systems.esp2_codec.system import ESP2CodecSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2CodecSystem)
