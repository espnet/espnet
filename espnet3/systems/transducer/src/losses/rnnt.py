"""RNN-T loss (Graves, 2012)."""

import torch

from espnet3.systems.transducer.src.kernels import require_kernels
from espnet3.systems.transducer.src.losses.base import BaseTransducerLoss, LossInput
from espnet3.systems.transducer.src.losses.joint import (
    compute_joint_log_probs,
    list_valid_positions,
)


class RNNTLoss(BaseTransducerLoss):
    """Exact RNN-T loss over the whole lattice, on the Triton kernels.

    Only the positions inside each utterance are evaluated, a tile at a time
    (:mod:`espnet3.systems.transducer.src.losses.joint`).

    Args:
        max_joint_rows: Lattice positions per tile. Lower it as the vocabulary
            grows.
        weight: Factor of this loss in the training objective.

    Raises:
        ValueError: If ``max_joint_rows`` is not positive.

    Examples:
        >>> RNNTLoss(max_joint_rows=1000).max_joint_rows
        1000

    """

    def __init__(self, max_joint_rows: int = 200000, weight: float = 1.0):
        """Validate and store the arguments."""
        super().__init__(weight)
        if max_joint_rows < 1:
            raise ValueError(f"max_joint_rows must be positive: {max_joint_rows}")
        self.max_joint_rows = max_joint_rows

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Compute the batch mean of the RNN-T loss.

        Args:
            inputs: Outputs of the model for one batch.

        Returns:
            A scalar tensor.

        Raises:
            RuntimeError: If the kernels cannot run on the inputs' device.

        """
        joint_network = inputs.joint_network
        decoder_out = inputs.compute_decoder_out()
        require_kernels(decoder_out.device)
        from espnet3.systems.transducer.src.kernels.lattice import (
            compute_rnnt_log_likelihood,
        )

        encoder = joint_network.lin_enc(inputs.encoder_out)
        decoder = joint_network.lin_dec(decoder_out)
        batch, frames = encoder.shape[:2]
        positions = decoder.size(1)
        lengths = (inputs.encoder_out_lens, inputs.target_lens)
        index = list_valid_positions(*lengths, frames, positions)
        # The label after a position; past the last one it is never used.
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[index[0], index[2]]
        blank_values, label_values = compute_joint_log_probs(
            joint_network,
            encoder,
            decoder,
            *index,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
        )
        blank = blank_values.new_zeros(batch, frames, positions)
        label = blank.clone()
        blank[index] = blank_values
        label[index] = label_values
        return -compute_rnnt_log_likelihood(blank, label[:, :, :-1], *lengths).mean()
