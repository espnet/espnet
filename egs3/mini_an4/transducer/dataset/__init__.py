"""Mini AN4 dataset module; the data is prepared as in the ESP2ASR recipe."""

from egs3.mini_an4.esp2_asr.dataset.builder import MiniAn4Builder as DatasetBuilder
from egs3.mini_an4.transducer.dataset.dataset import MiniAn4TransducerDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
