"""Normalizer of a simple joiner, ``logsumexp_v(am[t, v] + lm[u, v])``.

The sum ``am[t] + lm[u]`` over every ``(t, u)`` is as large as the output of a
joint network. The kernels read the two factors and never store it, in the
forward pass or in the backward pass.

This is optimized code written by Claude, sanity-checked by unit tests; see
:mod:`espnet3.systems.transducer.src.kernels`.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from espnet3.systems.transducer.src.kernels import on_device

_LOG_ZERO = tl.constexpr(-1e30)
_BLOCK = 1024


@triton.jit
def _forward_kernel(
    am_ptr, lm_ptr, norm_ptr, frames, positions, vocab, BLOCK: tl.constexpr
):
    """Normalize one ``(utterance, frame, position)`` per program.

    Adds ``am[t]`` and ``lm[u]`` a block of the vocabulary at a time and keeps a
    running logsumexp.

    Args:
        am_ptr: (B, T, V) frame scores.
        lm_ptr: (B, S, V) label scores.
        norm_ptr: (B, T, S) output.
        frames: ``T``.
        positions: ``S``.

    """
    n = tl.program_id(0).to(tl.int64)
    frame = n // positions
    u = n % positions
    am_row = am_ptr + frame * vocab
    lm_row = lm_ptr + ((frame // frames) * positions + u) * vocab
    offset = tl.arange(0, BLOCK)
    # Online logsumexp: the running maximum and the sum relative to it.
    high = tl.full((), -1e30, tl.float32)
    total = tl.full((), 0.0, tl.float32)
    for start in range(0, vocab, BLOCK):
        j = start + offset
        valid = j < vocab
        x = tl.load(am_row + j, mask=valid, other=0.0).to(tl.float32)
        x += tl.load(lm_row + j, mask=valid, other=0.0).to(tl.float32)
        x = tl.where(valid, x, _LOG_ZERO)
        new_high = tl.maximum(high, tl.max(x, 0))
        total = total * tl.exp(high - new_high) + tl.sum(tl.exp(x - new_high), 0)
        high = new_high
    tl.store(norm_ptr + n, high + tl.log(total))


@triton.jit
def _am_gradient_kernel(
    am_ptr,
    lm_ptr,
    norm_ptr,
    grad_ptr,
    out_ptr,
    frames,
    positions,
    vocab,
    BLOCK: tl.constexpr,
):
    """Gradient of the frame scores, per ``(utterance, frame)`` and vocabulary block.

    ``out[v] = sum_u grad[u] * softmax(am + lm[u])[v]``, with the softmax
    recomputed from the saved normalizer.

    """
    frame = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = j < vocab
    lm_base = (frame // frames) * positions
    am = tl.load(am_ptr + frame * vocab + j, mask=valid, other=0.0).to(tl.float32)
    out = tl.zeros([BLOCK], dtype=tl.float32)
    for u in range(0, positions):
        cell = frame * positions + u
        grad = tl.load(grad_ptr + cell)
        norm = tl.load(norm_ptr + cell)
        lm = tl.load(lm_ptr + (lm_base + u) * vocab + j, mask=valid, other=0.0)
        out += grad * tl.exp(am + lm.to(tl.float32) - norm)
    tl.store(out_ptr + frame * vocab + j, out, mask=valid)


@triton.jit
def _lm_gradient_kernel(
    am_ptr,
    lm_ptr,
    norm_ptr,
    grad_ptr,
    out_ptr,
    frames,
    positions,
    vocab,
    BLOCK: tl.constexpr,
):
    """Gradient of the label scores, per ``(utterance, position)`` and block.

    ``out[v] = sum_t grad[t] * softmax(am[t] + lm)[v]``.

    """
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = j < vocab
    first_frame = (row // positions) * frames
    u = row % positions
    lm = tl.load(lm_ptr + row * vocab + j, mask=valid, other=0.0).to(tl.float32)
    out = tl.zeros([BLOCK], dtype=tl.float32)
    for t in range(0, frames):
        frame = first_frame + t
        cell = frame * positions + u
        grad = tl.load(grad_ptr + cell)
        norm = tl.load(norm_ptr + cell)
        am = tl.load(am_ptr + frame * vocab + j, mask=valid, other=0.0)
        out += grad * tl.exp(am.to(tl.float32) + lm - norm)
    tl.store(out_ptr + row * vocab + j, out, mask=valid)


class _SimpleLogNormalizer(torch.autograd.Function):
    """Autograd wrapper of the three kernels of the simple joiner."""

    @staticmethod
    def forward(ctx, am, lm, known):
        am, lm = am.contiguous(), lm.contiguous()
        batch, frames, vocab = am.shape
        positions = lm.size(1)
        if known is None:
            norm = am.new_empty((batch, frames, positions), dtype=torch.float32)
            with on_device(am.device):
                _forward_kernel[(batch * frames * positions,)](
                    am, lm, norm, frames, positions, vocab, BLOCK=_BLOCK
                )
        else:
            norm = known.float().clone()
        ctx.save_for_backward(am, lm, norm)
        return norm

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        am, lm, norm = ctx.saved_tensors
        batch, frames, vocab = am.shape
        positions = lm.size(1)
        grad = grad.float().contiguous()
        blocks = -(-vocab // _BLOCK)
        am_grad = am.new_empty(am.shape, dtype=torch.float32)
        lm_grad = lm.new_empty(lm.shape, dtype=torch.float32)
        with on_device(am.device):
            _am_gradient_kernel[(batch * frames, blocks)](
                am, lm, norm, grad, am_grad, frames, positions, vocab, BLOCK=_BLOCK
            )
            _lm_gradient_kernel[(batch * positions, blocks)](
                am, lm, norm, grad, lm_grad, frames, positions, vocab, BLOCK=_BLOCK
            )
        return am_grad.to(am.dtype), lm_grad.to(lm.dtype), None


def simple_log_normalizer(
    am: torch.Tensor, lm: torch.Tensor, known: torch.Tensor | None = None
) -> torch.Tensor:
    """Return ``logsumexp(am[:, t] + lm[:, u])`` over the vocabulary.

    Args:
        am: Scores of each frame. (B, T, V)
        lm: Scores of each label position. (B, S, V)
        known: The result of an earlier call with the same values, to skip the
            forward kernel when only the graph has to be rebuilt. (B, T, S)

    Returns:
        (B, T, S) in float32.

    Raises:
        ValueError: If the shapes do not match. The kernels would otherwise
            read outside the inputs without an error.

    """
    if am.dim() != 3 or lm.dim() != 3 or am.shape[::2] != lm.shape[::2]:
        raise ValueError(f"Shapes: am {tuple(am.shape)}, lm {tuple(lm.shape)}")
    if min(am.shape) == 0 or lm.size(1) == 0:
        raise ValueError(f"Empty input: am {tuple(am.shape)}, lm {tuple(lm.shape)}")
    if known is not None and known.shape != (am.size(0), am.size(1), lm.size(1)):
        raise ValueError(f"known has shape {tuple(known.shape)}")
    return _SimpleLogNormalizer.apply(am, lm, known)
