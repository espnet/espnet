"""SentencePiece tokenizer utilities for ESPnet3 OWSM."""

from functools import partial

from espnet3.systems.base import sentencepiece as shared
from espnet3.systems.base.sentencepiece import add_special_tokens, prepare_sentences

__all__ = ["add_special_tokens", "prepare_sentences", "train_sentencepiece"]

# S2TTask looks up four separate symbols -- <sos>, <eos>, <sop>, <na> -- where
# ASR uses one combined <sos/eos>. <na> comes from nlsyms; the other three are
# appended here, in the order egs2/TEMPLATE/s2t1/s2t.sh writes them.
train_sentencepiece = partial(
    shared.train_sentencepiece, end_symbols=("<sos>", "<eos>", "<sop>")
)
