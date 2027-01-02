"""Evaluate the joint network only where a loss needs it.

The joint network is run tile by tile under activation checkpointing, so each
tile is recomputed in the backward pass and only one is held at a time. Of each
position only the blank and the next label's log-probability are kept. This is
the memory scheme of Flash RNN-T (Ashraf, 2026, arXiv:2610.23409), with other
kernels; the paper's speed figures do not apply.

Shapes here and in the losses: ``B`` utterances, ``T`` encoder frames, ``U``
labels, ``V`` tokens including blank, and ``N`` lattice positions. A position
``(utterance, frame, position)`` means that ``position`` labels have been
emitted when the model looks at ``frame``.
"""

from typing import Tuple

import torch
from torch.utils.checkpoint import checkpoint


def discard_legacy_kernels_key(legacy: dict) -> None:
    """Accept and ignore ``kernels: true``; refuse every other extra key."""
    # Saved model.yaml files of earlier trainings still contain `kernels: true`.
    if not legacy.pop("kernels", True):
        raise ValueError(
            "`kernels: false` is no longer supported: transducer losses always "
            "use the Triton kernels. Delete the key."
        )
    if legacy:
        raise TypeError(f"Unexpected arguments: {sorted(legacy)}")


def list_valid_positions(
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
    frames: int,
    positions: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """List the lattice positions inside each utterance.

    Args:
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)
        frames: Frames of the padded batch, ``T``.
        positions: Label positions of the padded batch, ``U + 1``.

    Returns:
        Utterance, frame and label position of each listed position, (N,) each.

    Examples:
        >>> index = list_valid_positions(
        ...     torch.tensor([2]), torch.tensor([0]), frames=3, positions=2
        ... )
        >>> [x.tolist() for x in index]
        [[0, 0], [0, 1], [0, 0]]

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


def compute_joint_log_probs(
    joint_network: torch.nn.Module,
    encoder: torch.Tensor,
    decoder: torch.Tensor,
    utterance_index: torch.Tensor,
    frame_index: torch.Tensor,
    position_index: torch.Tensor,
    next_label: torch.Tensor,
    vocab_size: int,
    max_joint_rows: int,
    extra_outputs: int = 0,
):
    """Compute blank and next-label log-probabilities at chosen positions.

    Args:
        joint_network: ESPnet2 joint network.
        encoder: Encoder outputs after ``lin_enc``. (B, T, H)
        decoder: Prediction outputs after ``lin_dec``. (B, U + 1, H)
        utterance_index: Utterance of each position. (N,)
        frame_index: Frame of each position. (N,)
        position_index: Labels emitted at each position. (N,)
        next_label: Label that follows each position. (N,)
        vocab_size: Joint outputs that are tokens, ``V``.
        max_joint_rows: Positions evaluated together.
        extra_outputs: Joint outputs after the tokens (the durations of TDT),
            normalized on their own.

    Returns:
        Two float32 tensors of shape (N,), and with ``extra_outputs`` the
        log-probabilities of those outputs, (N, extra_outputs).

    Raises:
        ValueError: If a label is not below ``vocab_size``.

    """
    # Imported here: only the losses need triton, not building a model.
    from espnet3.systems.transducer.src.kernels.logits import (
        compute_blank_and_target_log_probs,
    )

    def evaluate_tile(encoder, decoder, utterance, frame, position, labels):
        hidden = encoder[utterance, frame] + decoder[utterance, position]
        logits = joint_network(hidden, 0, no_projection=True)
        outputs = compute_blank_and_target_log_probs(logits, labels, vocab_size)
        if extra_outputs:
            extra = logits[:, vocab_size : vocab_size + extra_outputs]
            outputs = (*outputs, extra.float().log_softmax(-1))
        return outputs

    index = (utterance_index, frame_index, position_index, next_label)
    outputs = [
        checkpoint(evaluate_tile, encoder, decoder, *tile, use_reentrant=False)
        for tile in zip(*(x.split(max_joint_rows) for x in index))
    ]
    return tuple(torch.cat(parts) for parts in zip(*outputs))
