"""Entry point for the mini_an4 fixture ESP2GANSVS recipe."""

from espnet3.systems.esp2_gan_svs.system import ESP2GANSVSSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2GANSVSSystem)
