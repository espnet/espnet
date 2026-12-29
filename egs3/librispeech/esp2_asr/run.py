"""Entry point for the LibriSpeech 960h ESP2ASR recipe."""

from espnet3.systems.esp2_asr.system import ASRSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ASRSystem)
