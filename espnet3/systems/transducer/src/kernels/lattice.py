"""RNN-T forward-backward on the GPU.

One program handles one utterance and holds a whole row of the lattice (all
label positions of one frame) in registers, so the only loop is over frames.
Labels chain within a frame:

    alpha[t, u] = logadd(alpha[t, u - 1] + label[t, u - 1], arrival[u])

Each position is the map ``x -> logadd(x + m, c)``, and an associative scan
composes these maps. Nothing is subtracted, so an impossible transition
(``-inf`` or anything at or below ``-1e30``) costs no precision.

This is optimized code written by Claude, sanity-checked by unit tests; see
:mod:`espnet3.systems.transducer.src.kernels`.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from espnet3.systems.transducer.src.kernels import on_device

# Log-probability of an impossible transition. Every value in the kernels is
# kept at or above it, so no infinity or NaN arises inside them.
_LOG_ZERO = tl.constexpr(-1e30)


@triton.jit
def _then(m1, c1, m2, c2):
    """Compose two maps ``x -> logadd(x + m, c)``, the first applied first.

    The result is again such a map, with ``m = m1 + m2`` and
    ``c = logadd(c1 + m2, c2)``. The composition is associative, which lets
    ``tl.associative_scan`` solve a recursion along the label axis in parallel.

    """
    a = c1 + m2
    c = tl.maximum(a, c2) + tl.log(1 + tl.exp(-tl.abs(a - c2)))
    return m1 + m2, tl.maximum(c, _LOG_ZERO)


@triton.jit
def _forward_kernel(
    blank_ptr,
    label_ptr,
    frame_ptr,
    length_ptr,
    alpha_ptr,
    total_ptr,
    nan_ptr,
    max_frames,
    positions,
    BLOCK: tl.constexpr,
):
    """Forward recursion of one utterance per program.

    Reads the blank (B, T, U + 1) and label (B, T, U) log-probabilities row by
    row, writes ``alpha`` (B, T, U + 1) in float64, the total log-likelihood to
    ``total`` (B,), and 1 to ``nan`` (B,) if a value the utterance uses is NaN.

    Args:
        frame_ptr: Frames of each utterance.
        length_ptr: Labels of each utterance.
        max_frames: ``T``, for the row offsets.
        positions: ``U + 1``.
        BLOCK: Smallest power of two holding ``positions``.

    """
    b = tl.program_id(0).to(tl.int64)
    frames = tl.load(frame_ptr + b)
    labels = tl.load(length_ptr + b)
    u = tl.arange(0, BLOCK)
    inside = u < positions
    # The label arc that enters position u leaves position u - 1.
    entered = inside & (u > 0)
    used = u <= labels
    row = b * max_frames * positions
    label_row = b * max_frames * (positions - 1)

    arrival = tl.where(u == 0, 0.0, _LOG_ZERO).to(tl.float64)
    has_nan = tl.zeros([BLOCK], dtype=tl.int32)
    for t in range(0, frames):
        enter = tl.load(
            label_ptr + label_row + t * (positions - 1) + u - 1, mask=entered, other=0.0
        ).to(tl.float64)
        blank = tl.load(blank_ptr + row + t * positions + u, mask=inside, other=0.0).to(
            tl.float64
        )
        # A comparison with NaN is false, so NaN would pass for impossible.
        has_nan = has_nan | (used & ((enter != enter) | (blank != blank))).to(tl.int32)
        enter = tl.where(entered & (enter > _LOG_ZERO), enter, _LOG_ZERO)
        blank = tl.where(inside & (blank > _LOG_ZERO), blank, _LOG_ZERO)
        _, alpha = tl.associative_scan((enter, arrival), 0, _then)
        tl.store(alpha_ptr + row + t * positions + u, alpha, mask=inside)
        arrival = tl.maximum(alpha + blank, _LOG_ZERO)

    tl.store(total_ptr + b, tl.sum(tl.where(u == labels, arrival, 0.0), 0))
    tl.store(nan_ptr + b, tl.max(has_nan, 0))


@triton.jit
def _backward_kernel(
    blank_ptr,
    label_ptr,
    frame_ptr,
    length_ptr,
    beta_ptr,
    max_frames,
    positions,
    BLOCK: tl.constexpr,
):
    """Backward recursion of one utterance per program.

    Writes ``beta`` (B, T + 1, U + 1) in float64, from the last frame of each
    utterance to the first. The arguments are those of :func:`_forward_kernel`.
    The arc posteriors, and so the gradients, are formed outside the kernel.

    """
    b = tl.program_id(0).to(tl.int64)
    frames = tl.load(frame_ptr + b)
    labels = tl.load(length_ptr + b)
    u = tl.arange(0, BLOCK)
    inside = u < positions
    has_label = u < positions - 1
    row = b * max_frames * positions
    label_row = b * max_frames * (positions - 1)
    beta_row = b * (max_frames + 1) * positions

    beta = tl.where(u == labels, 0.0, _LOG_ZERO).to(tl.float64)
    tl.store(beta_ptr + beta_row + frames * positions + u, beta, mask=inside)
    for i in range(0, frames):
        t = frames - 1 - i
        label = tl.load(
            label_ptr + label_row + t * (positions - 1) + u, mask=has_label, other=0.0
        ).to(tl.float64)
        blank = tl.load(blank_ptr + row + t * positions + u, mask=inside, other=0.0).to(
            tl.float64
        )
        label = tl.where(has_label & (label > _LOG_ZERO), label, _LOG_ZERO)
        blank = tl.where(inside & (blank > _LOG_ZERO), blank, _LOG_ZERO)
        leave = tl.maximum(blank + beta, _LOG_ZERO)
        # beta[u] = logadd(beta[u + 1] + label[u], leave[u]), from the last u.
        _, beta = tl.associative_scan((label, leave), 0, _then, reverse=True)
        tl.store(beta_ptr + beta_row + t * positions + u, beta, mask=inside)


class _LatticeLogLikelihood(torch.autograd.Function):
    """Autograd wrapper of the two lattice kernels.

    The gradient of an arc is its posterior, ``alpha * arc * beta / total``.
    """

    @staticmethod
    def forward(ctx, blank, label, frame_lengths, label_lengths):
        blank, label = blank.contiguous(), label.contiguous()
        frame_lengths = frame_lengths.int().contiguous()
        label_lengths = label_lengths.int().contiguous()
        batch, frames, positions = blank.shape
        block = 1 << (positions - 1).bit_length()
        # float64 from the start: -1e30 does not fit in half precision.
        alpha = blank.new_full(
            (batch, frames, positions), _LOG_ZERO.value, dtype=torch.float64
        )
        total = alpha.new_zeros(batch)
        has_nan = frame_lengths.new_zeros(batch)
        with on_device(blank.device):
            _forward_kernel[(batch,)](
                blank,
                label,
                frame_lengths,
                label_lengths,
                alpha,
                total,
                has_nan,
                frames,
                positions,
                BLOCK=block,
            )
        total = total.masked_fill(has_nan > 0, float("nan"))
        ctx.save_for_backward(blank, label, frame_lengths, label_lengths, alpha, total)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        blank, label, frame_lengths, label_lengths, alpha, total = ctx.saved_tensors
        batch, frames, positions = blank.shape
        block = 1 << (positions - 1).bit_length()
        beta = alpha.new_full((batch, frames + 1, positions), _LOG_ZERO.value)
        with on_device(blank.device):
            _backward_kernel[(batch,)](
                blank,
                label,
                frame_lengths,
                label_lengths,
                beta,
                frames,
                positions,
                BLOCK=block,
            )
        # Posterior of each arc: alpha * arc * beta / total. It is 0 for every
        # arc of an utterance that has no path, and NaN where the input had NaN.
        device = blank.device
        time = torch.arange(frames, device=device)[None, :, None]
        position = torch.arange(positions, device=device)[None, None, :]
        inside = (time < frame_lengths[:, None, None]) & (
            position <= label_lengths[:, None, None]
        )
        has_label = inside[:, :, :-1] & (
            position[:, :, :-1] < label_lengths[:, None, None]
        )
        scale = total[:, None, None]
        has_path = scale > _LOG_ZERO.value / 2
        is_nan = scale.isnan()
        grad = grad[:, None, None]

        def posterior(before, arc, after, used):
            log_posterior = before + arc.double() + after - scale
            # The arc is only impossible, not NaN, when it is -inf.
            log_posterior = log_posterior.masked_fill(arc <= _LOG_ZERO.value, -1e30)
            value = torch.where(used & has_path, log_posterior.exp(), 0.0)
            value = value.masked_fill(used & is_nan, float("nan"))
            return (grad * value).to(arc.dtype)

        return (
            posterior(alpha, blank, beta[:, 1:], inside),
            posterior(alpha[:, :, :-1], label, beta[:, :-1, 1:], has_label),
            None,
            None,
        )


def rnnt_log_likelihood(
    blank: torch.Tensor,
    label: torch.Tensor,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
) -> torch.Tensor:
    """RNN-T log-likelihood of each utterance, with its gradient.

    Args:
        blank: Log-probability of blank at ``(t, u)``. (B, T, U + 1)
        label: Log-probability of the next label at ``(t, u)``. (B, T, U)
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)

    Returns:
        (B,) in float64. A log-probability of ``-inf``, or at or below
        ``-1e30``, is an impossible transition: an utterance with no path gets a
        value near ``-1e30`` and gradients of 0. NaN anywhere in the part of the
        inputs that an utterance uses makes its value and gradients NaN.

    Raises:
        ValueError: If the shapes do not match or a length does not fit them.
            The kernel would otherwise read outside the inputs without an error.

    """
    batch, frames, positions = blank.shape
    if label.shape != (batch, frames, positions - 1):
        raise ValueError(f"Shapes: blank {blank.shape}, label {label.shape}")
    for name, lengths, limit in [
        ("frame_lengths", frame_lengths, frames),
        ("label_lengths", label_lengths, positions - 1),
    ]:
        if lengths.shape != (batch,) or not (
            0 <= int(lengths.min()) and int(lengths.max()) <= limit
        ):
            raise ValueError(f"{name} must be {batch} values in [0, {limit}]")
    return _LatticeLogLikelihood.apply(blank, label, frame_lengths, label_lengths)
