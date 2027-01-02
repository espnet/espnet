"""Mini AN4 LACE dataset module: own builder, waveform-only items."""

from egs3.mini_an4.lace.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.lace.dataset.dataset import MiniAn4LACEDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
