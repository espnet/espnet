"""Token-and-Duration Transducer loss (Xu et al., 2023, arXiv:2304.06795)."""

from typing import Sequence

import torch

from espnet3.systems.transducer.src.kernels import kernels_available
from espnet3.systems.transducer.src.lattice import lattice_log_likelihood
from espnet3.systems.transducer.src.losses.base import LossInput, TransducerLoss
from espnet3.systems.transducer.src.losses.memory import (
    joint_log_probs,
    valid_positions,
)
from espnet3.systems.transducer.src.losses.rnnt import rnnt_loss


class TDTLoss(TransducerLoss):
    """TDT loss. The joint network predicts a token and a duration.

    The joint output is ``V`` token logits followed by one logit per duration,
    each part normalized on its own.

    With ``kernels`` the joint network is evaluated in tiles, as in
    :class:`~espnet3.systems.transducer.src.losses.memory.FlashRNNTLoss`, and
    the lattice recursion runs as a Triton kernel. The loss is the same.

    Args:
        durations: Durations in encoder frames. Must contain 1, so that every
            utterance has a path.
        sigma: Logit under-normalization: subtracted from the token
            log-probabilities during training to encourage long durations.
        omega: Probability of using the RNN-T loss on the token logits for a
            training batch instead of the TDT loss. Validation always uses TDT.
        weight: Factor of this loss in the training objective.
        kernels: Use the tiles and the Triton kernels. Needs ``triton`` and a
            CUDA device.
        max_joint_rows: Lattice positions per tile, with ``kernels``. Lower it
            as the vocabulary grows.

    Raises:
        ValueError: If an argument is out of range.

    """

    def __init__(
        self,
        durations: Sequence[int] = (0, 1, 2, 3, 4),
        sigma: float = 0.05,
        omega: float = 0.0,
        weight: float = 1.0,
        kernels: bool = False,
        max_joint_rows: int = 25000,
    ):
        """Validate and store the arguments."""
        super().__init__(weight)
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
        self.kernels = kernels
        self.max_joint_rows = max_joint_rows
        self.sigma = sigma
        self.omega = omega
        self.extra_outputs = len(durations)

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the TDT (or sampled RNN-T) loss."""
        use_rnnt = (
            self.training and self.omega > 0 and torch.rand(()).item() < self.omega
        )
        if self.kernels:
            return self._forward_in_tiles(inputs, use_rnnt)
        logits = inputs.joint().float()
        vocab = inputs.vocab_size
        lengths = (inputs.encoder_out_lens, inputs.target_lens)

        if use_rnnt:
            return rnnt_loss(logits[..., :vocab], inputs.targets, *lengths).mean()

        token = logits[..., :vocab].log_softmax(dim=-1)
        if self.training:
            token = token - self.sigma
        duration = logits[..., vocab:].log_softmax(dim=-1)
        batch, frames = token.shape[:2]
        labels = inputs.targets.size(1)
        index = inputs.targets[:, None, :, None].expand(batch, frames, labels, 1)

        blank = token[..., :1] + duration
        label = token[:, :, :-1].gather(3, index) + duration[:, :, :-1]
        return -lattice_log_likelihood(blank, label, self.durations, *lengths).mean()

    def _forward_in_tiles(self, inputs: LossInput, use_rnnt: bool) -> torch.Tensor:
        """Return the same loss from tiles of the joint network and the kernels."""
        joint_network = inputs.joint_network
        encoder = joint_network.lin_enc(inputs.encoder_out)
        decoder = joint_network.lin_dec(inputs.decoder_out())
        if not kernels_available(encoder.device):
            raise RuntimeError(f"Triton kernels cannot run on {encoder.device}")
        # Imported here: only this setting needs triton.
        from espnet3.systems.transducer.src.kernels.lattice import (
            rnnt_log_likelihood,
        )
        from espnet3.systems.transducer.src.kernels.tdt import tdt_log_likelihood

        batch, frames = encoder.shape[:2]
        positions = decoder.size(1)
        lengths = (inputs.encoder_out_lens, inputs.target_lens)
        b, t, u = valid_positions(*lengths, frames, positions)
        # The label after position u; past the last one it is never used.
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[b, u]
        blank_values, label_values, duration_values = joint_log_probs(
            joint_network,
            encoder,
            decoder,
            b,
            t,
            u,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
            True,
            extra_outputs=len(self.durations),
        )
        blank = blank_values.new_zeros(batch, frames, positions)
        label = blank.clone()
        duration = blank_values.new_zeros(batch, frames, positions, len(self.durations))
        blank[b, t, u] = blank_values
        label[b, t, u] = label_values
        duration[b, t, u] = duration_values
        label = label[:, :, :-1]

        if use_rnnt:
            return -rnnt_log_likelihood(blank, label, *lengths).mean()
        if self.training:
            blank, label = blank - self.sigma, label - self.sigma
        return -tdt_log_likelihood(
            blank, label, duration, self.durations, *lengths
        ).mean()
