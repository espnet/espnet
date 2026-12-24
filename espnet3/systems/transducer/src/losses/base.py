"""Interface of a transducer training loss."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class LossInput:
    """What a loss may use.

    Attributes:
        encoder_out: Encoder outputs. (B, T, D_enc)
        encoder_out_lens: Number of frames of each utterance. (B,)
        targets: Label IDs padded with 0. (B, U)
        target_lens: Number of labels of each utterance. (B,)
        joint: Returns the joint network logits (B, T, U + 1, V + E), where
            ``E`` is ``extra_outputs``. Computed on the first call only, so a
            model trained without a joint-based loss never pays for it.
        vocab_size: ``V``, including blank at ID 0.
        decoder_out: Returns the prediction network outputs (B, U + 1, D_dec),
            computed on the first call only.
        joint_network: For losses that evaluate only part of the lattice.

    """

    encoder_out: torch.Tensor
    encoder_out_lens: torch.Tensor
    targets: torch.Tensor
    target_lens: torch.Tensor
    joint: Callable[[], torch.Tensor]
    vocab_size: int
    decoder_out: Callable[[], torch.Tensor] = None
    joint_network: torch.nn.Module = None


class TransducerLoss(torch.nn.Module, ABC):
    """Base class of the losses of :class:`TransducerModel`.

    Args:
        weight: Factor of this loss in the training objective.

    Examples:
        A new loss needs only ``forward``, and ``build`` if it has parameters::

            class MyLoss(TransducerLoss):
                def forward(self, inputs):
                    return inputs.joint().square().mean()

    """

    # Joint network outputs this loss needs beyond the vocabulary.
    extra_outputs: int = 0

    def __init__(self, weight: float = 1.0):
        """Store the weight."""
        super().__init__()
        self.weight = weight

    def build(self, encoder_size: int, decoder_size: int, vocab_size: int) -> None:
        """Create layers that depend on the model's sizes.

        Args:
            encoder_size: Encoder output size.
            decoder_size: Prediction network output size.
            vocab_size: Vocabulary size, including blank.

        """

    @abstractmethod
    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the loss, averaged over the batch.

        Args:
            inputs: Outputs of the model for one batch.

        Returns:
            A scalar tensor.

        """
