"""Token-and-Duration Transducer loss (Xu et al., 2023, arXiv:2304.06795)."""

from typing import Sequence

import torch

from espnet3.systems.transducer.src.kernels import require_kernels
from espnet3.systems.transducer.src.losses.base import BaseTransducerLoss, LossInput
from espnet3.systems.transducer.src.losses.joint import (
    compute_joint_log_probs,
    discard_legacy_kernels_key,
    list_valid_positions,
)


class TDTLoss(BaseTransducerLoss):
    """TDT loss. The joint network predicts a token and a duration.

    The joint output is ``V`` token logits followed by one logit per duration,
    each part normalized on its own. The joint network is evaluated in tiles
    (:mod:`espnet3.systems.transducer.src.losses.joint`) and the lattice
    recursion runs as a Triton kernel.

    Args:
        durations: Durations in encoder frames. Must contain 1, so that every
            utterance has a path.
        sigma: Logit under-normalization: subtracted from the token
            log-probabilities during training to encourage long durations.
        omega: Probability of using the RNN-T loss on the token logits for a
            training batch instead of the TDT loss. Validation always uses TDT.
        weight: Factor of this loss in the training objective.
        max_joint_rows: Lattice positions per tile. Lower it as the vocabulary
            grows.

    Raises:
        ValueError: If an argument is out of range.

    Examples:
        >>> TDTLoss(durations=[0, 1, 2]).extra_outputs
        3

    """

    def __init__(
        self,
        durations: Sequence[int] = (0, 1, 2, 3, 4),
        sigma: float = 0.05,
        omega: float = 0.0,
        weight: float = 1.0,
        max_joint_rows: int = 25000,
        **legacy,
    ):
        """Validate and store the arguments."""
        super().__init__(weight)
        discard_legacy_kernels_key(legacy)
        durations = [int(d) for d in durations]
        if 1 not in durations or min(durations) < 0:
            raise ValueError(f"durations must be >= 0 and contain 1: {durations}")
        if len(set(durations)) != len(durations):
            raise ValueError(f"durations must be distinct: {durations}")
        if not 0.0 <= omega <= 1.0:
            raise ValueError(f"omega must be in [0, 1]: {omega}")
        if max_joint_rows < 1:
            raise ValueError(f"max_joint_rows must be positive: {max_joint_rows}")
        self.durations = durations
        self.max_joint_rows = max_joint_rows
        self.sigma = sigma
        self.omega = omega
        self.extra_outputs = len(durations)

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Compute the batch mean of the TDT (or sampled RNN-T) loss.

        Args:
            inputs: Outputs of the model for one batch.

        Returns:
            A scalar tensor.

        Raises:
            RuntimeError: If the kernels cannot run on the inputs' device.

        """
        use_rnnt = (
            self.training and self.omega > 0 and torch.rand(()).item() < self.omega
        )
        joint_network = inputs.joint_network
        decoder_out = inputs.compute_decoder_out()
        require_kernels(decoder_out.device)
        # Imported here: only computing a loss needs triton.
        from espnet3.systems.transducer.src.kernels.lattice import (
            compute_rnnt_log_likelihood,
        )
        from espnet3.systems.transducer.src.kernels.tdt import (
            compute_tdt_log_likelihood,
        )

        encoder = joint_network.lin_enc(inputs.encoder_out)
        decoder = joint_network.lin_dec(decoder_out)
        batch, frames = encoder.shape[:2]
        positions = decoder.size(1)
        lengths = (inputs.encoder_out_lens, inputs.target_lens)
        index = list_valid_positions(*lengths, frames, positions)
        # The label after a position; past the last one it is never used.
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[index[0], index[2]]
        blank_values, label_values, duration_values = compute_joint_log_probs(
            joint_network,
            encoder,
            decoder,
            *index,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
            extra_outputs=len(self.durations),
        )
        blank = blank_values.new_zeros(batch, frames, positions)
        label = blank.clone()
        duration = blank_values.new_zeros(batch, frames, positions, len(self.durations))
        blank[index] = blank_values
        label[index] = label_values
        duration[index] = duration_values
        label = label[:, :, :-1]

        if use_rnnt:
            return -compute_rnnt_log_likelihood(blank, label, *lengths).mean()
        if self.training:
            blank, label = blank - self.sigma, label - self.sigma
        return -compute_tdt_log_likelihood(
            blank, label, duration, self.durations, *lengths
        ).mean()
