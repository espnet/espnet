"""LibriSpeech 100h dataset module.

The raw-directory-backed dataset is this recipe's default, used whenever a
training config omits ``data_src`` (the common case, see
``conf/tuning/training_e_branchformer.yaml``). The Lhotse-backed alternative
is opted into per training config by pointing ``data_src`` directly at
``egs3.librispeech_100.esp2_asr.dataset.lhotse_dataset`` (see
``conf/train_with_lhotse.yaml``), rather than being swapped in here.
"""

from egs3.librispeech_100.esp2_asr.dataset.builder import (
    LibriSpeech100Builder as DatasetBuilder,
)
from egs3.librispeech_100.esp2_asr.dataset.dataset import (
    LibriSpeech100Dataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
