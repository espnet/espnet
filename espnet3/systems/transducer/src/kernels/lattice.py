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

from espnet3.systems.transducer.src.kernels import LOG_ZERO, use_device

# Log-probability of an impossible transition. Every value in the kernels is
# kept at or above it, so no infinity or NaN arises inside them.
_IMPOSSIBLE = tl.constexpr(LOG_ZERO)


@triton.jit
def _compose_maps(weight1, offset1, weight2, offset2):
    """Compose two maps ``x -> logadd(x + m, c)``, the first applied first.

    The result is again such a map, with ``m = m1 + m2`` and
    ``c = logadd(c1 + m2, c2)``. The composition is associative, which lets
    ``tl.associative_scan`` solve a recursion along the label axis in parallel.

    """
    through = offset1 + weight2
    offset = tl.maximum(through, offset2) + tl.log(
        1 + tl.exp(-tl.abs(through - offset2))
    )
    return weight1 + weight2, tl.maximum(offset, _IMPOSSIBLE)


@triton.jit
def _run_forward_kernel(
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
    utterance = tl.program_id(0).to(tl.int64)
    frames = tl.load(frame_ptr + utterance)
    labels = tl.load(length_ptr + utterance)
    position = tl.arange(0, BLOCK)
    inside = position < positions
    # The label arc that enters position u leaves position u - 1.
    entered = inside & (position > 0)
    used = position <= labels
    row = utterance * max_frames * positions
    label_row = utterance * max_frames * (positions - 1)

    arrival = tl.where(position == 0, 0.0, _IMPOSSIBLE).to(tl.float64)
    has_nan = tl.zeros([BLOCK], dtype=tl.int32)
    for frame in range(0, frames):
        enter = tl.load(
            label_ptr + label_row + frame * (positions - 1) + position - 1,
            mask=entered,
            other=0.0,
        ).to(tl.float64)
        blank = tl.load(
            blank_ptr + row + frame * positions + position, mask=inside, other=0.0
        ).to(tl.float64)
        # A comparison with NaN is false, so NaN would pass for impossible.
        has_nan = has_nan | (used & ((enter != enter) | (blank != blank))).to(tl.int32)
        enter = tl.where(entered & (enter > _IMPOSSIBLE), enter, _IMPOSSIBLE)
        blank = tl.where(inside & (blank > _IMPOSSIBLE), blank, _IMPOSSIBLE)
        _, alpha = tl.associative_scan((enter, arrival), 0, _compose_maps)
        tl.store(alpha_ptr + row + frame * positions + position, alpha, mask=inside)
        arrival = tl.maximum(alpha + blank, _IMPOSSIBLE)

    tl.store(
        total_ptr + utterance, tl.sum(tl.where(position == labels, arrival, 0.0), 0)
    )
    tl.store(nan_ptr + utterance, tl.max(has_nan, 0))


@triton.jit
def _run_backward_kernel(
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
    utterance to the first. The arguments are those of :func:`_run_forward_kernel`.
    The arc posteriors, and so the gradients, are formed outside the kernel.

    """
    utterance = tl.program_id(0).to(tl.int64)
    frames = tl.load(frame_ptr + utterance)
    labels = tl.load(length_ptr + utterance)
    position = tl.arange(0, BLOCK)
    inside = position < positions
    has_label = position < positions - 1
    row = utterance * max_frames * positions
    label_row = utterance * max_frames * (positions - 1)
    beta_row = utterance * (max_frames + 1) * positions

    beta = tl.where(position == labels, 0.0, _IMPOSSIBLE).to(tl.float64)
    tl.store(beta_ptr + beta_row + frames * positions + position, beta, mask=inside)
    for step in range(0, frames):
        frame = frames - 1 - step
        label = tl.load(
            label_ptr + label_row + frame * (positions - 1) + position,
            mask=has_label,
            other=0.0,
        ).to(tl.float64)
        blank = tl.load(
            blank_ptr + row + frame * positions + position, mask=inside, other=0.0
        ).to(tl.float64)
        label = tl.where(has_label & (label > _IMPOSSIBLE), label, _IMPOSSIBLE)
        blank = tl.where(inside & (blank > _IMPOSSIBLE), blank, _IMPOSSIBLE)
        leave = tl.maximum(blank + beta, _IMPOSSIBLE)
        # beta[u] = logadd(beta[u + 1] + label[u], leave[u]), from the last u.
        _, beta = tl.associative_scan((label, leave), 0, _compose_maps, reverse=True)
        tl.store(beta_ptr + beta_row + frame * positions + position, beta, mask=inside)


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
            (batch, frames, positions), _IMPOSSIBLE.value, dtype=torch.float64
        )
        total = alpha.new_zeros(batch)
        has_nan = frame_lengths.new_zeros(batch)
        with use_device(blank.device):
            _run_forward_kernel[(batch,)](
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
        beta = alpha.new_full((batch, frames + 1, positions), _IMPOSSIBLE.value)
        with use_device(blank.device):
            _run_backward_kernel[(batch,)](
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
        has_path = scale > _IMPOSSIBLE.value / 2
        is_nan = scale.isnan()
        grad = grad[:, None, None]

        def compute_posterior(before, arc, after, used):
            log_posterior = before + arc.double() + after - scale
            # The arc is only impossible, not NaN, when it is -inf.
            log_posterior = log_posterior.masked_fill(arc <= _IMPOSSIBLE.value, -1e30)
            value = torch.where(used & has_path, log_posterior.exp(), 0.0)
            value = value.masked_fill(used & is_nan, float("nan"))
            return (grad * value).to(arc.dtype)

        return (
            compute_posterior(alpha, blank, beta[:, 1:], inside),
            compute_posterior(alpha[:, :, :-1], label, beta[:, :-1, 1:], has_label),
            None,
            None,
        )


def compute_rnnt_log_likelihood(
    blank: torch.Tensor,
    label: torch.Tensor,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
) -> torch.Tensor:
    """Compute the RNN-T log-likelihood of each utterance, with its gradient.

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

    Examples:
        >>> log_half = torch.full((1, 2, 2), -0.6931).cuda()  # doctest: +SKIP
        >>> compute_rnnt_log_likelihood(  # doctest: +SKIP
        ...     log_half, log_half[:, :, :1], torch.tensor([2]), torch.tensor([1])
        ... ).shape
        torch.Size([1])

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
