"""Stage entrypoint for this recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.snoar.system import SNOARSystem

if __name__ == "__main__":
    launch(SNOARSystem)
