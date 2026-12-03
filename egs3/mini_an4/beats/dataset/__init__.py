"""Mini AN4 dataset module for BEATs pre-training smoke tests."""

from egs3.mini_an4.beats.dataset.dataset import MiniAn4BeatsDataset as Dataset
from egs3.mini_an4.esp2_asr.dataset.builder import MiniAn4Builder as DatasetBuilder

__all__ = ["Dataset", "DatasetBuilder"]
