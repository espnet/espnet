"""Blank and target log-probabilities without storing the whole softmax.

This is optimized code written by Claude, sanity-checked by unit tests; see
:mod:`espnet3.systems.transducer.src.kernels`.
"""

import torch
import triton
import triton.language as tl

from espnet3.systems.transducer.src.kernels import LOG_ZERO, use_device

_IMPOSSIBLE = tl.constexpr(LOG_ZERO)
_BLOCK = 1024


@triton.jit
def _run_forward_kernel(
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
    row_index = tl.program_id(0)
    # int64: rows times their width can exceed the int32 range.
    row_ptr = logit_ptr + row_index.to(tl.int64) * width
    offset = tl.arange(0, BLOCK)
    # Online logsumexp: the running maximum and the sum relative to it.
    # Both start as float32 tensors, so their type does not change in the loop.
    # The maximum starts finite: a tile of -inf would otherwise give NaN.
    maximum = tl.full((), -1e30, tl.float32)
    relative_sum = tl.full((), 0.0, tl.float32)
    for start in range(0, vocab, BLOCK):
        column = start + offset
        logit = tl.load(row_ptr + column, mask=column < vocab, other=0.0).to(tl.float32)
        logit = tl.where(column < vocab, logit, _IMPOSSIBLE)
        new_maximum = tl.maximum(maximum, tl.max(logit, 0))
        relative_sum = relative_sum * tl.exp(maximum - new_maximum) + tl.sum(
            tl.exp(logit - new_maximum), 0
        )
        maximum = new_maximum
    log_normalizer = maximum + tl.log(relative_sum)
    target = tl.load(target_ptr + row_index)
    tl.store(norm_ptr + row_index, log_normalizer)
    tl.store(blank_ptr + row_index, tl.load(row_ptr).to(tl.float32) - log_normalizer)
    tl.store(
        label_ptr + row_index, tl.load(row_ptr + target).to(tl.float32) - log_normalizer
    )


@triton.jit
def _run_backward_kernel(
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
    row_index = tl.program_id(0)
    start_of_row = row_index.to(tl.int64) * width
    offset = tl.arange(0, BLOCK)
    target = tl.load(target_ptr + row_index)
    norm = tl.load(norm_ptr + row_index)
    blank_grad = tl.load(blank_grad_ptr + row_index)
    label_grad = tl.load(label_grad_ptr + row_index)
    for start in range(0, vocab, BLOCK):
        column = start + offset
        inside = column < vocab
        logit = tl.load(logit_ptr + start_of_row + column, mask=inside, other=0.0)
        grad = -(blank_grad + label_grad) * tl.exp(logit.to(tl.float32) - norm)
        grad += tl.where(column == 0, blank_grad, 0.0)
        grad += tl.where(column == target, label_grad, 0.0)
        tl.store(out_ptr + start_of_row + column, grad, mask=inside)


class _BlankAndTarget(torch.autograd.Function):
    """Autograd wrapper of the two logit kernels; saves no softmax."""

    @staticmethod
    def forward(ctx, logits, targets, vocab):
        logits, targets = logits.contiguous(), targets.contiguous()
        rows, width = logits.shape
        ctx.vocab = vocab
        blank = logits.new_zeros(rows, dtype=torch.float32)
        label, norm = blank.clone(), blank.clone()
        with use_device(logits.device):
            _run_forward_kernel[(rows,)](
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
        with use_device(logits.device):
            _run_backward_kernel[(rows,)](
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


def compute_blank_and_target_log_probs(
    logits: torch.Tensor, targets: torch.Tensor, vocab_size: int | None = None
):
    """Compute ``log_softmax(logits)`` at ID 0 and at ``targets``.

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

    Examples:
        >>> logits = torch.zeros(2, 4).cuda()  # doctest: +SKIP
        >>> blank, label = compute_blank_and_target_log_probs(  # doctest: +SKIP
        ...     logits, torch.tensor([1, 3]).cuda()
        ... )

    """
    if logits.dim() != 2 or targets.shape != logits.shape[:1]:
        raise ValueError(f"Shapes: logits {logits.shape}, targets {targets.shape}")
    vocab = logits.size(1) if vocab_size is None else vocab_size
    if not 0 < vocab <= logits.size(1):
        raise ValueError(f"vocab_size {vocab} for logits {tuple(logits.shape)}")
    if targets.numel() and not (0 <= int(targets.min()) and int(targets.max()) < vocab):
        raise ValueError(f"Targets must be in [0, {vocab})")
    return _BlankAndTarget.apply(logits, targets, vocab)
