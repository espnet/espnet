"""AMI SOT dataset module."""

from egs3.ami.esp2_s2t.dataset.builder import AmiSotBuilder as DatasetBuilder
from egs3.ami.esp2_s2t.dataset.dataset import AmiSotDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
