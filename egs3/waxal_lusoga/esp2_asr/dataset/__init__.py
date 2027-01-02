"""WAXAL Lusoga dataset module: the builder for create_dataset and the dataset class.

The system looks up ``DatasetBuilder`` and ``Dataset`` in this module when a
dataset entry of the training config omits ``data_src``.
"""

from egs3.waxal_lusoga.esp2_asr.dataset.builder import (
    WaxalLusogaBuilder as DatasetBuilder,
)
from egs3.waxal_lusoga.esp2_asr.dataset.dataset import WaxalLusogaDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
