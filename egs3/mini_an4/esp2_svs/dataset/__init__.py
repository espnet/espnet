"""Mini AN4 SVS dataset module: the ASR recipe's builder, singing items."""

from egs3.mini_an4.esp2_asr.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.esp2_svs.dataset.dataset import MiniAn4SVSDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
