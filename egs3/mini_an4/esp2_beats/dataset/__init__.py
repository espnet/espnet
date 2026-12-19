"""Mini AN4 dataset module for BEATs pre-training smoke tests."""

from egs3.mini_an4.esp2_beats.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.esp2_beats.dataset.dataset import MiniAn4BeatsDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
