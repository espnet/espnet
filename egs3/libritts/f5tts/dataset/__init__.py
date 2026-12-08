"""LibriTTS dataset module."""

from egs3.libritts.f5tts.dataset.builder import LibriTTSBuilder as DatasetBuilder
from egs3.libritts.f5tts.dataset.dataset import LibriTTSDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
