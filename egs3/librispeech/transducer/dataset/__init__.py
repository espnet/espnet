"""LibriSpeech 960h dataset module, backed by an omniio dump."""

from egs3.librispeech.transducer.dataset.builder import (
    LibriSpeechOmniIOBuilder as DatasetBuilder,
)
from egs3.librispeech_100.esp2_asr.dataset.omniio.dataset import (
    LibriSpeech100OmniIODataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
