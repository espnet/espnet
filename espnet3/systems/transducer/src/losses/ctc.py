"""Auxiliary CTC loss on the encoder outputs."""

import torch

from espnet3.systems.transducer.src.losses.base import BaseTransducerLoss, LossInput


class CTCLoss(BaseTransducerLoss):
    """CTC loss through its own projection of the encoder outputs.

    Args:
        weight: Factor of this loss in the training objective.
        dropout_rate: Dropout applied to the encoder outputs.

    Examples:
        >>> loss = CTCLoss(weight=0.3)
        >>> loss.build(encoder_size=8, decoder_size=4, vocab_size=10)
        >>> loss.projection.out_features
        10

    """

    def __init__(self, weight: float = 0.3, dropout_rate: float = 0.0):
        """Store the arguments."""
        super().__init__(weight)
        self.dropout_rate = dropout_rate
        self.projection = None

    def build(self, encoder_size: int, decoder_size: int, vocab_size: int) -> None:
        """Create the projection.

        Args:
            encoder_size: Encoder output size.
            decoder_size: Unused.
            vocab_size: Vocabulary size, including blank.

        """
        self.projection = torch.nn.Linear(encoder_size, vocab_size)

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Compute the sum of the CTC losses divided by the batch size.

        Args:
            inputs: Outputs of the model for one batch.

        Returns:
            A scalar tensor.

        """
        hidden = torch.nn.functional.dropout(
            inputs.encoder_out, self.dropout_rate, self.training
        )
        log_probs = self.projection(hidden).float().log_softmax(-1).transpose(0, 1)
        loss = torch.nn.functional.ctc_loss(
            log_probs,
            inputs.targets,
            inputs.encoder_out_lens,
            inputs.target_lens,
            blank=0,
            reduction="sum",
            zero_infinity=True,
        )
        return loss / inputs.encoder_out.size(0)
