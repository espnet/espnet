"""LibriTTS dataset module for the LACE recipe."""

from egs3.libritts.lace.dataset.builder import LibriTTSBuilder as DatasetBuilder
from egs3.libritts.lace.dataset.dataset import LibriTTSCodecDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
