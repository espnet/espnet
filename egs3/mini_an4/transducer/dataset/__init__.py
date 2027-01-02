"""Mini AN4 dataset module of the transducer recipe."""

from egs3.mini_an4.transducer.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.transducer.dataset.dataset import MiniAn4Dataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
