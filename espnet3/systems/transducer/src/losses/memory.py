"""Exact RNN-T losses that keep less of the joint network in memory.

Both return the value and gradients of :class:`RNNTLoss`. The joint network is
run piece by piece under activation checkpointing, so each piece is recomputed
in the backward pass and only one is held at a time.
"""

import torch
from torch.utils.checkpoint import checkpoint

from espnet3.systems.transducer.src.kernels import kernels_available
from espnet3.systems.transducer.src.lattice import LOG_ZERO, lattice_log_likelihood
from espnet3.systems.transducer.src.losses.base import LossInput, TransducerLoss
from espnet3.systems.transducer.src.losses.rnnt import rnnt_loss


def valid_positions(
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
    frames: int,
    positions: int,
):
    """List the lattice positions ``(b, t, u)`` inside each utterance.

    Args:
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)
        frames: Frames of the padded batch.
        positions: Label positions of the padded batch, ``U + 1``.

    Returns:
        Three index tensors of shape (N,).

    """
    device = frame_lengths.device
    valid = (
        torch.arange(frames, device=device)[None, :, None]
        < frame_lengths[:, None, None]
    ) & (
        torch.arange(positions, device=device)[None, None, :]
        <= label_lengths[:, None, None]
    )
    return valid.nonzero(as_tuple=True)


def joint_log_probs(
    joint_network,
    encoder: torch.Tensor,
    decoder: torch.Tensor,
    b: torch.Tensor,
    t: torch.Tensor,
    u: torch.Tensor,
    next_label: torch.Tensor,
    vocab_size: int,
    max_joint_rows: int,
    kernels: bool,
    extra_outputs: int = 0,
):
    """Blank and next-label log-probabilities at chosen lattice positions.

    Args:
        joint_network: ESPnet2 joint network.
        encoder: Encoder outputs after ``lin_enc``. (B, T, H)
        decoder: Prediction outputs after ``lin_dec``. (B, U + 1, H)
        b: Utterance of each position. (N,)
        t: Frame of each position. (N,)
        u: Labels emitted at each position. (N,)
        next_label: Label that follows each position. (N,)
        vocab_size: Joint outputs that are tokens.
        max_joint_rows: Positions evaluated together.
        kernels: Normalize with the Triton kernel.
        extra_outputs: Joint outputs after the tokens (the durations of TDT),
            normalized on their own.

    Returns:
        Two float32 tensors of shape (N,), and with ``extra_outputs`` the
        log-probabilities of those outputs, (N, extra_outputs).

    """
    if kernels:
        # Imported here: only this setting needs triton.
        from espnet3.systems.transducer.src.kernels.logits import (
            blank_and_target_log_probs,
        )

    def tile(encoder, decoder, b, t, u, labels):
        hidden = encoder[b, t] + decoder[b, u]
        logits = joint_network(hidden, 0, no_projection=True)
        if kernels:
            outputs = blank_and_target_log_probs(logits, labels, vocab_size)
        else:
            log_probs = logits[:, :vocab_size].float().log_softmax(-1)
            outputs = log_probs[:, 0], log_probs.gather(1, labels[:, None])[:, 0]
        if extra_outputs:
            extra = logits[:, vocab_size : vocab_size + extra_outputs]
            outputs = (*outputs, extra.float().log_softmax(-1))
        return outputs

    outputs = [
        checkpoint(tile, encoder, decoder, *indices, use_reentrant=False)
        for indices in zip(*(x.split(max_joint_rows) for x in (b, t, u, next_label)))
    ]
    return tuple(torch.cat(parts) for parts in zip(*outputs))


class FlashRNNTLoss(TransducerLoss):
    """Tiled RNN-T loss after Flash RNN-T (Ashraf, 2026, arXiv:2610.23409).

    Only the valid ``(t, u)`` positions of the batch are evaluated, a tile at a
    time, and of each only the blank and the next label's log-probability are
    kept. By default this is the paper's memory scheme in plain PyTorch. With
    ``kernels`` the normalization and the lattice recursion run as Triton
    kernels (:mod:`espnet3.systems.transducer.src.kernels`); these are not the
    paper's kernels, and its speed figures do not apply.

    Args:
        max_joint_rows: Lattice positions per tile.
        weight: Factor of this loss in the training objective.
        kernels: Use the Triton kernels. Needs ``triton`` and a CUDA device.

    Raises:
        ValueError: If ``max_joint_rows`` is not positive.

    """

    def __init__(
        self,
        max_joint_rows: int = 200000,
        weight: float = 1.0,
        kernels: bool = False,
    ):
        """Store the settings."""
        super().__init__(weight)
        if max_joint_rows < 1:
            raise ValueError(f"max_joint_rows must be positive: {max_joint_rows}")
        self.max_joint_rows = max_joint_rows
        self.kernels = kernels

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the RNN-T loss."""
        joint_network = inputs.joint_network
        encoder = joint_network.lin_enc(inputs.encoder_out)
        decoder = joint_network.lin_dec(inputs.decoder_out())
        batch, frames = encoder.shape[:2]
        positions = decoder.size(1)
        targets, frame_lengths = inputs.targets, inputs.encoder_out_lens
        label_lengths = inputs.target_lens

        device = encoder.device
        if self.kernels and not kernels_available(device):
            raise RuntimeError(f"Triton kernels cannot run on {device}")
        b, t, u = valid_positions(frame_lengths, label_lengths, frames, positions)
        # The label after position u; past the last one it is never used.
        next_label = torch.nn.functional.pad(targets, (0, 1))[b, u]
        blank_values, label_values = joint_log_probs(
            joint_network,
            encoder,
            decoder,
            b,
            t,
            u,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
            self.kernels,
        )
        blank = encoder.new_zeros(batch, frames, positions, dtype=torch.float)
        label = blank.clone()
        blank[b, t, u] = blank_values
        label[b, t, u] = label_values
        label = label[:, :, :-1]

        if self.kernels:
            from espnet3.systems.transducer.src.kernels.lattice import (
                rnnt_log_likelihood,
            )

            return -rnnt_log_likelihood(
                blank, label, frame_lengths, label_lengths
            ).mean()
        return -lattice_log_likelihood(
            torch.stack([torch.full_like(blank, LOG_ZERO), blank], dim=-1),
            torch.stack([label, torch.full_like(label, LOG_ZERO)], dim=-1),
            (0, 1),
            frame_lengths,
            label_lengths,
        ).mean()


class FusedBatchRNNTLoss(TransducerLoss):
    """Joint network and loss over sub-batches, as NeMo's ``fused_batch_size``.

    Each sub-batch is trimmed to its own longest utterance and transcript. The
    encoder and the prediction network still run on the whole batch.

    Args:
        fused_batch_size: Utterances per sub-batch.
        weight: Factor of this loss in the training objective.

    Raises:
        ValueError: If ``fused_batch_size`` is not positive.

    """

    def __init__(self, fused_batch_size: int = 4, weight: float = 1.0):
        """Store the sub-batch size."""
        super().__init__(weight)
        if fused_batch_size < 1:
            raise ValueError(f"fused_batch_size must be positive: {fused_batch_size}")
        self.fused_batch_size = fused_batch_size

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the batch mean of the RNN-T loss."""
        joint_network = inputs.joint_network

        def part(encoder, decoder, targets, frame_lengths, label_lengths):
            logits = joint_network(encoder.unsqueeze(2), decoder.unsqueeze(1))
            return rnnt_loss(
                logits[..., : inputs.vocab_size],
                targets,
                frame_lengths,
                label_lengths,
            ).sum()

        decoder_out = inputs.decoder_out()
        total = 0.0
        for start in range(0, len(inputs.targets), self.fused_batch_size):
            rows = slice(start, start + self.fused_batch_size)
            frame_lengths = inputs.encoder_out_lens[rows]
            label_lengths = inputs.target_lens[rows]
            frames, labels = int(frame_lengths.max()), int(label_lengths.max())
            total = total + checkpoint(
                part,
                inputs.encoder_out[rows, :frames],
                decoder_out[rows, : labels + 1],
                inputs.targets[rows, :labels],
                frame_lengths,
                label_lengths,
                use_reentrant=False,
            )
        return total / len(inputs.targets)
