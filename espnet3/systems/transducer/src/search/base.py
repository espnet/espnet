"""Interface of a transducer search algorithm."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Hypothesis:
    """One decoding result.

    Attributes:
        yseq: Label IDs without blank.
        score: Log-probability; comparable only within one search algorithm.

    """

    yseq: List[int]
    score: float


class BaseTransducerSearch(ABC):
    """Base class of the search algorithms.

    A search holds only its settings, so it can be built from a config before
    the model exists and reused across utterances.
    """

    @abstractmethod
    def __call__(self, encoder_out: torch.Tensor, model) -> List[Hypothesis]:
        """Decode one utterance.

        Args:
            encoder_out: Encoder outputs. (T, D_enc)
            model: The :class:`TransducerModel` that produced them.

        Returns:
            Hypotheses, best first.

        """

    def search_batch(
        self, encoder_out: torch.Tensor, lengths: torch.Tensor, model
    ) -> List[List[Hypothesis]]:
        """Decode a padded batch, by default one utterance at a time.

        Args:
            encoder_out: (B, T, D_enc)
            lengths: Number of frames of each utterance. (B,)
            model: The model that produced ``encoder_out``.

        Returns:
            The hypotheses of each utterance.

        """
        return [self(out[:n], model) for out, n in zip(encoder_out, lengths)]
