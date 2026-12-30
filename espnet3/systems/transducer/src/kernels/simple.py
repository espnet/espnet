"""Normalizer of a simple joiner: frame scores plus label scores.

The sum of the two over every frame and label position is as large as the output of a
joint network. The kernels read the two factors and never store it, in the
forward pass or in the backward pass.

This is optimized code written by Claude, sanity-checked by unit tests; see
:mod:`espnet3.systems.transducer.src.kernels`.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from espnet3.systems.transducer.src.kernels import LOG_ZERO, use_device

_IMPOSSIBLE = tl.constexpr(LOG_ZERO)
_BLOCK = 1024


@triton.jit
def _run_forward_kernel(
    frame_score_ptr,
    label_score_ptr,
    norm_ptr,
    frames,
    positions,
    vocab,
    BLOCK: tl.constexpr,
):
    """Normalize one ``(utterance, frame, position)`` per program.

    Adds the frame and label scores a block of the vocabulary at a time and keeps a
    running logsumexp.

    Args:
        frame_score_ptr: (B, T, V) frame scores.
        label_score_ptr: (B, S, V) label scores.
        norm_ptr: (B, T, S) output.
        frames: ``T``.
        positions: ``S``.

    """
    index = tl.program_id(0).to(tl.int64)
    frame = index // positions
    position = index % positions
    frame_row = frame_score_ptr + frame * vocab
    label_row = label_score_ptr + ((frame // frames) * positions + position) * vocab
    offset = tl.arange(0, BLOCK)
    # Online logsumexp: the running maximum and the sum relative to it.
    maximum = tl.full((), -1e30, tl.float32)
    relative_sum = tl.full((), 0.0, tl.float32)
    for start in range(0, vocab, BLOCK):
        column = start + offset
        valid = column < vocab
        score = tl.load(frame_row + column, mask=valid, other=0.0).to(tl.float32)
        score += tl.load(label_row + column, mask=valid, other=0.0).to(tl.float32)
        score = tl.where(valid, score, _IMPOSSIBLE)
        new_maximum = tl.maximum(maximum, tl.max(score, 0))
        relative_sum = relative_sum * tl.exp(maximum - new_maximum) + tl.sum(
            tl.exp(score - new_maximum), 0
        )
        maximum = new_maximum
    tl.store(norm_ptr + index, maximum + tl.log(relative_sum))


@triton.jit
def _compute_frame_score_gradient(
    frame_score_ptr,
    label_score_ptr,
    norm_ptr,
    grad_ptr,
    out_ptr,
    frames,
    positions,
    vocab,
    BLOCK: tl.constexpr,
):
    """Gradient of the frame scores, per ``(utterance, frame)`` and vocabulary block.

    ``out[v] = sum_u grad[u] * softmax(frame + label[u])[v]``, with the softmax
    recomputed from the saved normalizer.

    """
    frame = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = column < vocab
    first_label_row = (frame // frames) * positions
    frame_scores = tl.load(
        frame_score_ptr + frame * vocab + column, mask=valid, other=0.0
    ).to(tl.float32)
    out = tl.zeros([BLOCK], dtype=tl.float32)
    for position in range(0, positions):
        cell = frame * positions + position
        grad = tl.load(grad_ptr + cell)
        norm = tl.load(norm_ptr + cell)
        label_scores = tl.load(
            label_score_ptr + (first_label_row + position) * vocab + column,
            mask=valid,
            other=0.0,
        )
        out += grad * tl.exp(frame_scores + label_scores.to(tl.float32) - norm)
    tl.store(out_ptr + frame * vocab + column, out, mask=valid)


@triton.jit
def _compute_label_score_gradient(
    frame_score_ptr,
    label_score_ptr,
    norm_ptr,
    grad_ptr,
    out_ptr,
    frames,
    positions,
    vocab,
    BLOCK: tl.constexpr,
):
    """Gradient of the label scores, per ``(utterance, position)`` and block.

    ``out[v] = sum_t grad[t] * softmax(frame[t] + label)[v]``.

    """
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = column < vocab
    first_frame = (row // positions) * frames
    position = row % positions
    label_scores = tl.load(
        label_score_ptr + row * vocab + column, mask=valid, other=0.0
    ).to(tl.float32)
    out = tl.zeros([BLOCK], dtype=tl.float32)
    for step in range(0, frames):
        frame = first_frame + step
        cell = frame * positions + position
        grad = tl.load(grad_ptr + cell)
        norm = tl.load(norm_ptr + cell)
        frame_scores = tl.load(
            frame_score_ptr + frame * vocab + column, mask=valid, other=0.0
        )
        out += grad * tl.exp(frame_scores.to(tl.float32) + label_scores - norm)
    tl.store(out_ptr + row * vocab + column, out, mask=valid)


class _SimpleLogNormalizer(torch.autograd.Function):
    """Autograd wrapper of the three kernels of the simple joiner."""

    @staticmethod
    def forward(ctx, frame_scores, label_scores, known):
        frame_scores, label_scores = (
            frame_scores.contiguous(),
            label_scores.contiguous(),
        )
        batch, frames, vocab = frame_scores.shape
        positions = label_scores.size(1)
        if known is None:
            norm = frame_scores.new_empty(
                (batch, frames, positions), dtype=torch.float32
            )
            with use_device(frame_scores.device):
                _run_forward_kernel[(batch * frames * positions,)](
                    frame_scores,
                    label_scores,
                    norm,
                    frames,
                    positions,
                    vocab,
                    BLOCK=_BLOCK,
                )
        else:
            norm = known.float().clone()
        ctx.save_for_backward(frame_scores, label_scores, norm)
        return norm

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        frame_scores, label_scores, norm = ctx.saved_tensors
        batch, frames, vocab = frame_scores.shape
        positions = label_scores.size(1)
        grad = grad.float().contiguous()
        blocks = -(-vocab // _BLOCK)
        frame_score_grad = frame_scores.new_empty(
            frame_scores.shape, dtype=torch.float32
        )
        label_score_grad = label_scores.new_empty(
            label_scores.shape, dtype=torch.float32
        )
        with use_device(frame_scores.device):
            _compute_frame_score_gradient[(batch * frames, blocks)](
                frame_scores,
                label_scores,
                norm,
                grad,
                frame_score_grad,
                frames,
                positions,
                vocab,
                BLOCK=_BLOCK,
            )
            _compute_label_score_gradient[(batch * positions, blocks)](
                frame_scores,
                label_scores,
                norm,
                grad,
                label_score_grad,
                frames,
                positions,
                vocab,
                BLOCK=_BLOCK,
            )
        return (
            frame_score_grad.to(frame_scores.dtype),
            label_score_grad.to(label_scores.dtype),
            None,
        )


def compute_simple_log_normalizer(
    frame_scores: torch.Tensor,
    label_scores: torch.Tensor,
    known: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``logsumexp`` of frame plus label scores over the vocabulary.

    Args:
        frame_scores: Scores of each frame. (B, T, V)
        label_scores: Scores of each label position. (B, S, V)
        known: The result of an earlier call with the same values, to skip the
            forward kernel when only the graph has to be rebuilt. (B, T, S)

    Returns:
        (B, T, S) in float32.

    Raises:
        ValueError: If the shapes do not match. The kernels would otherwise
            read outside the inputs without an error.

    Examples:
        >>> scores = torch.zeros(1, 2, 4).cuda()  # doctest: +SKIP
        >>> compute_simple_log_normalizer(scores, scores).shape  # doctest: +SKIP
        torch.Size([1, 2, 2])

    """
    if (
        frame_scores.dim() != 3
        or label_scores.dim() != 3
        or frame_scores.shape[::2] != label_scores.shape[::2]
    ):
        raise ValueError(
            f"Shapes: frame_scores {tuple(frame_scores.shape)}, "
            f"label_scores {tuple(label_scores.shape)}"
        )
    if min(frame_scores.shape) == 0 or label_scores.size(1) == 0:
        raise ValueError(
            f"Empty input: frame_scores {tuple(frame_scores.shape)}, "
            f"label_scores {tuple(label_scores.shape)}"
        )
    if known is not None and known.shape != (
        frame_scores.size(0),
        frame_scores.size(1),
        label_scores.size(1),
    ):
        raise ValueError(f"known has shape {tuple(known.shape)}")
    return _SimpleLogNormalizer.apply(frame_scores, label_scores, known)
