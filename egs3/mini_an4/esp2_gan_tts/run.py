"""Entry point for the mini_an4 fixture ESP2GANTTS recipe."""

from espnet3.systems.esp2_gan_tts.system import ESP2GANTTSSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2GANTTSSystem)
