"""Mini AN4 speaker verification dataset module."""

from egs3.mini_an4.esp2_spk.dataset.builder import MiniAn4SPKBuilder as DatasetBuilder
from egs3.mini_an4.esp2_spk.dataset.dataset import MiniAn4SPKDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
