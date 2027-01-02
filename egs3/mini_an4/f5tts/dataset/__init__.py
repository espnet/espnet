"""Mini AN4 F5-TTS dataset module: own builder, TTS items."""

from egs3.mini_an4.f5tts.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.f5tts.dataset.dataset import MiniAn4F5TTSDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
