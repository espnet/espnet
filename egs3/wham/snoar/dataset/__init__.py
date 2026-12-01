"""WHAM! dataset module of the SNOAR recipe.

The recipe reads its manifests with the SNOAR system's own datasets
(``espnet3.systems.snoar.src.data.noisy``); this module builds them.

``UtteranceDataset`` reads whole recordings for the ``infer`` stage; the
inference config names it by its class path,
``egs3.wham.snoar.dataset.UtteranceDataset``.
"""

from egs3.wham.snoar.dataset.builder import WHAMBuilder
from espnet3.systems.snoar.src.data.noisy import NoisyCropDataset, UtteranceDataset

Dataset = NoisyCropDataset
DatasetBuilder = WHAMBuilder

__all__ = ["Dataset", "DatasetBuilder", "UtteranceDataset"]
