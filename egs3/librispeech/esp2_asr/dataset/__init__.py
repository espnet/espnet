"""LibriSpeech 960h dataset module backed by an omniio dump."""

from egs3.librispeech.esp2_asr.dataset.builder import (
    LibriSpeechOmniIOBuilder as DatasetBuilder,
)
from egs3.librispeech.esp2_asr.dataset.dataset import (
    LibriSpeechOmniIODataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
