"""Entry point for the AISHELL-1 + LibriSpeech transducer recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.transducer.system import TransducerSystem

if __name__ == "__main__":
    launch(TransducerSystem)
