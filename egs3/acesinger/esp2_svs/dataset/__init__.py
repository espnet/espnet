"""ACE-Opencpop dataset module."""

from egs3.acesinger.esp2_svs.dataset.builder import ACEOpencpopBuilder as DatasetBuilder
from egs3.acesinger.esp2_svs.dataset.dataset import ACEOpencpopDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
