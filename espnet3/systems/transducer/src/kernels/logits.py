"""Blank and target log-probabilities without storing the whole softmax.

This is optimized code written by Claude, sanity-checked by unit tests; see
:mod:`espnet3.systems.transducer.src.kernels`.
"""

import torch
import triton
import triton.language as tl

from espnet3.systems.transducer.src.kernels import on_device

_LOG_ZERO = tl.constexpr(-1e30)
_BLOCK = 1024


@triton.jit
def _forward_kernel(
    logit_ptr,
    target_ptr,
    blank_ptr,
    label_ptr,
    norm_ptr,
    width,
    vocab,
    BLOCK: tl.constexpr,
):
    """Normalize one row of logits per program, keeping two of its values.

    The row is read ``BLOCK`` entries at a time with a running logsumexp, so the
    softmax is never stored. Writes the log-normalizer, and the log-probabilities
    of blank (ID 0) and of the target.

    Args:
        logit_ptr: (N, width) logits.
        target_ptr: (N,) label IDs.
        width: Outputs per row, which may exceed ``vocab``.
        vocab: Outputs that are normalized.

    """
    n = tl.program_id(0)
    # int64: rows times their width can exceed the int32 range.
    row = logit_ptr + n.to(tl.int64) * width
    offset = tl.arange(0, BLOCK)
    # Online logsumexp: the running maximum and the sum relative to it.
    # Both start as float32 tensors, so their type does not change in the loop.
    # The maximum starts finite: a tile of -inf would otherwise give NaN.
    high = tl.full((), -1e30, tl.float32)
    total = tl.full((), 0.0, tl.float32)
    for start in range(0, vocab, BLOCK):
        j = start + offset
        x = tl.load(row + j, mask=j < vocab, other=0.0).to(tl.float32)
        x = tl.where(j < vocab, x, _LOG_ZERO)
        new_high = tl.maximum(high, tl.max(x, 0))
        total = total * tl.exp(high - new_high) + tl.sum(tl.exp(x - new_high), 0)
        high = new_high
    norm = high + tl.log(total)
    target = tl.load(target_ptr + n)
    tl.store(norm_ptr + n, norm)
    tl.store(blank_ptr + n, tl.load(row).to(tl.float32) - norm)
    tl.store(label_ptr + n, tl.load(row + target).to(tl.float32) - norm)


@triton.jit
def _backward_kernel(
    logit_ptr,
    target_ptr,
    norm_ptr,
    blank_grad_ptr,
    label_grad_ptr,
    out_ptr,
    width,
    vocab,
    BLOCK: tl.constexpr,
):
    """Gradient of one row of logits per program.

    For output ``v`` it is ``blank_grad * [v == 0] + label_grad * [v == target]
    - (blank_grad + label_grad) * softmax(v)``, recomputed from the logits and the
    saved normalizer. Columns from ``vocab`` on are left as they were.

    """
    n = tl.program_id(0)
    start_of_row = n.to(tl.int64) * width
    offset = tl.arange(0, BLOCK)
    target = tl.load(target_ptr + n)
    norm = tl.load(norm_ptr + n)
    blank_grad = tl.load(blank_grad_ptr + n)
    label_grad = tl.load(label_grad_ptr + n)
    for start in range(0, vocab, BLOCK):
        j = start + offset
        inside = j < vocab
        x = tl.load(logit_ptr + start_of_row + j, mask=inside, other=0.0)
        grad = -(blank_grad + label_grad) * tl.exp(x.to(tl.float32) - norm)
        grad += tl.where(j == 0, blank_grad, 0.0)
        grad += tl.where(j == target, label_grad, 0.0)
        tl.store(out_ptr + start_of_row + j, grad, mask=inside)


class _BlankAndTarget(torch.autograd.Function):
    """Autograd wrapper of the two logit kernels; saves no softmax."""

    @staticmethod
    def forward(ctx, logits, targets, vocab):
        logits, targets = logits.contiguous(), targets.contiguous()
        rows, width = logits.shape
        ctx.vocab = vocab
        blank = logits.new_zeros(rows, dtype=torch.float32)
        label, norm = blank.clone(), blank.clone()
        with on_device(logits.device):
            _forward_kernel[(rows,)](
                logits, targets, blank, label, norm, width, vocab, BLOCK=_BLOCK
            )
        ctx.save_for_backward(logits, targets, norm)
        return blank, label

    @staticmethod
    def backward(ctx, blank_grad, label_grad):
        logits, targets, norm = ctx.saved_tensors
        rows, width = logits.shape
        # Zero for the outputs after the vocabulary, which the kernel skips.
        grad = logits.new_zeros((rows, width), dtype=torch.float32)
        with on_device(logits.device):
            _backward_kernel[(rows,)](
                logits,
                targets,
                norm,
                blank_grad.float().contiguous(),
                label_grad.float().contiguous(),
                grad,
                width,
                ctx.vocab,
                BLOCK=_BLOCK,
            )
        return grad.to(logits.dtype), None, None


def blank_and_target_log_probs(
    logits: torch.Tensor, targets: torch.Tensor, vocab_size: int | None = None
):
    """Return ``log_softmax(logits)`` at ID 0 and at ``targets``.

    Args:
        logits: (N, V), blank at ID 0. With ``vocab_size`` the rows may hold
            more outputs after the vocabulary, which are left alone.
        targets: Label ID of each row. (N,)
        vocab_size: ``V`` if the rows are wider.

    Returns:
        Two float32 tensors of shape (N,).

    Raises:
        ValueError: If the shapes do not match or a target is not below V. The
            kernel would otherwise read outside the logits without an error.

    """
    if logits.dim() != 2 or targets.shape != logits.shape[:1]:
        raise ValueError(f"Shapes: logits {logits.shape}, targets {targets.shape}")
    vocab = logits.size(1) if vocab_size is None else vocab_size
    if not 0 < vocab <= logits.size(1):
        raise ValueError(f"vocab_size {vocab} for logits {tuple(logits.shape)}")
    if targets.numel() and not (0 <= int(targets.min()) and int(targets.max()) < vocab):
        raise ValueError(f"Targets must be in [0, {vocab})")
    return _BlankAndTarget.apply(logits, targets, vocab)
