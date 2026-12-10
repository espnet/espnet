"""Entry point for the Bagpiper SpeechLM recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.speechlm.system import SpeechLMSystem

if __name__ == "__main__":
    launch(SpeechLMSystem)
