"""Monotonic RNN-T loss: at most one label per frame."""

import torch

from espnet3.systems.transducer.src.lattice import lattice_log_likelihood
from espnet3.systems.transducer.src.losses.base import LossInput, TransducerLoss


class MonotonicRNNTLoss(TransducerLoss):
    """RNN-T in which a label, like blank, moves one frame forward.

    An utterance with more labels than frames has no alignment and contributes
    zero. Decode with ``GreedySearch(max_symbols_per_frame=1)``.
    """

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the loss."""
        log_probs = inputs.joint()[..., : inputs.vocab_size].float().log_softmax(-1)
        batch, frames = log_probs.shape[:2]
        targets = inputs.targets
        index = targets[:, None, :, None].expand(batch, frames, targets.size(1), 1)
        nll = -lattice_log_likelihood(
            log_probs[..., :1],
            log_probs[:, :, :-1].gather(3, index),
            (1,),
            inputs.encoder_out_lens,
            inputs.target_lens,
        )
        return torch.where(inputs.target_lens <= inputs.encoder_out_lens, nll, 0).mean()
