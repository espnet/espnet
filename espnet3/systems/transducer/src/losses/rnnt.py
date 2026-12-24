"""RNN-T loss (Graves, 2012)."""

import torch

from espnet3.systems.transducer.src.lattice import LOG_ZERO, lattice_log_likelihood
from espnet3.systems.transducer.src.losses.base import LossInput, TransducerLoss


def rnnt_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
) -> torch.Tensor:
    """Compute the RNN-T negative log-likelihood of each utterance.

    Args:
        logits: Token logits with blank at ID 0. (B, T, U + 1, V)
        targets: Label IDs. (B, U)
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)

    Returns:
        Loss of each utterance. (B,)

    """
    log_probs = logits.float().log_softmax(dim=-1)
    batch, frames, _, vocab = log_probs.shape
    index = targets[:, None, :, None].expand(batch, frames, targets.size(1), 1)
    blank = log_probs[..., 0]
    label = log_probs[:, :, :-1].gather(3, index).squeeze(3)
    assert targets.numel() == 0 or int(targets.max()) < vocab

    # Durations (0, 1): a label stays on its frame and blank moves one frame.
    return -lattice_log_likelihood(
        torch.stack([torch.full_like(blank, LOG_ZERO), blank], dim=-1),
        torch.stack([label, torch.full_like(label, LOG_ZERO)], dim=-1),
        (0, 1),
        frame_lengths,
        label_lengths,
    )


class RNNTLoss(TransducerLoss):
    """RNN-T loss in PyTorch; no external transducer library is needed."""

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the RNN-T loss."""
        logits = inputs.joint()[..., : inputs.vocab_size]
        return rnnt_loss(
            logits, inputs.targets, inputs.encoder_out_lens, inputs.target_lens
        ).mean()
