"""ESC-50 dataset module backed by an omniio dump."""

from egs3.esc50.esp2_cls.dataset.omniio.builder import (
    ESC50OmniIOBuilder as DatasetBuilder,
)
from egs3.esc50.esp2_cls.dataset.omniio.dataset import (
    ESC50OmniIODataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
