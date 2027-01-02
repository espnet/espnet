"""Multimodal data loader registry for SpeechLM."""

from espnet3.systems.speechlm.src.dataloader.multimodal_loader.audio_loader import (
    KaldiAudioReader,
    LhotseAudioReader,
    OmniIOAudioReader,
)
from espnet3.systems.speechlm.src.dataloader.multimodal_loader.dialogue_loader import (
    DialogueReader,
    OmniIODialogueLoader,
)
from espnet3.systems.speechlm.src.dataloader.multimodal_loader.text_loader import (
    OmniIOTextReader,
    TextReader,
)

ALL_DATA_LOADERS = {
    "lhotse_audio": LhotseAudioReader,
    "omniio_audio": OmniIOAudioReader,
    "text": TextReader,
    "omniio_text": OmniIOTextReader,
    "dialogue": DialogueReader,
    "omniio_dialogue": OmniIODialogueLoader,
    "kaldi_audio": KaldiAudioReader,
}

__all__ = [
    "ALL_DATA_LOADERS",
]
