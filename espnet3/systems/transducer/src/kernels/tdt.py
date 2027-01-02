"""Token-and-Duration Transducer forward-backward on the GPU.

As in :mod:`espnet3.systems.transducer.src.kernels.lattice`, one program
handles one utterance and holds a row of the lattice in registers. An emission
of duration ``d`` leaves frame ``t`` for frame ``t + d``, so a row reads the
``d`` earlier rows back from memory; labels of duration 0 chain within the
frame through the same scan of maps ``x -> logadd(x + m, c)``.

This is optimized code written by Claude, sanity-checked by unit tests; see
:mod:`espnet3.systems.transducer.src.kernels`.
"""

from typing import Sequence

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from espnet3.systems.transducer.src.kernels import LOG_ZERO, use_device

# Log-probability of an impossible transition; see the lattice kernels.
_IMPOSSIBLE = tl.constexpr(LOG_ZERO)


@triton.jit
def _add_log_probs(first, second):
    """Return ``log(exp(a) + exp(b))``, at least the floor of impossibility."""
    added = tl.maximum(first, second) + tl.log(1 + tl.exp(-tl.abs(first - second)))
    return tl.maximum(added, _IMPOSSIBLE)


@triton.jit
def _drop_impossible(value, mask):
    """Return ``x`` in float64 where ``mask`` holds and it is above the floor.

    NaN compares false, so it counts as impossible here; the caller reports it.

    """
    return tl.where(mask & (value > _IMPOSSIBLE), value.to(tl.float64), _IMPOSSIBLE)


@triton.jit
def _compose_maps(weight1, offset1, weight2, offset2):
    """Compose two maps ``x -> logadd(x + m, c)``, the first applied first.

    As in the lattice kernels; it chains the labels of duration 0 in a frame.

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
    duration_ptr,
    value_ptr,
    frame_ptr,
    length_ptr,
    alpha_ptr,
    total_ptr,
    max_frames,
    positions,
    count,
    zero_index,
    BLOCK: tl.constexpr,
):
    """TDT forward recursion of one utterance per program.

    Row ``t`` of ``alpha`` (B, T + 1, U + 1) collects, for every duration ``d``, a
    blank from ``(t - d, u)`` and a label from ``(t - d, u - 1)``, then chains the
    labels of duration 0 within the frame. Writes the log-likelihood to ``total``.

    Args:
        label_ptr: (B, T, U + 1), padded by one column to the layout of blank.
        duration_ptr: (B, T, U + 1, D) duration log-probabilities.
        value_ptr: The ``D`` durations in frames.
        zero_index: Index of duration 0, or -1 without it.
        BLOCK: Smallest power of two holding ``positions``.

    """
    utterance = tl.program_id(0).to(tl.int64)
    frames = tl.load(frame_ptr + utterance)
    labels = tl.load(length_ptr + utterance)
    position = tl.arange(0, BLOCK)
    inside = position < positions
    # The label arc that enters position u leaves position u - 1.
    entered = inside & (position > 0)
    row = utterance * max_frames * positions
    alpha_row = utterance * (max_frames + 1) * positions

    alpha = tl.where(position == 0, 0.0, _IMPOSSIBLE).to(tl.float64)
    for frame in range(0, frames + 1):
        arrival = tl.where((position == 0) & (frame == 0), 0.0, _IMPOSSIBLE).to(
            tl.float64
        )
        for index in range(0, count):
            duration_frames = tl.load(value_ptr + index)
            # An emission of duration d that left frame t - d.
            leaves = (duration_frames > 0) & (duration_frames <= frame)
            here = inside & leaves
            before = entered & leaves
            cell = row + tl.maximum(frame - duration_frames, 0) * positions + position
            source = (
                alpha_row
                + tl.maximum(frame - duration_frames, 0) * positions
                + position
            )
            stay = _drop_impossible(
                tl.load(blank_ptr + cell, mask=here, other=0.0), here
            )
            stay += _drop_impossible(
                tl.load(duration_ptr + cell * count + index, mask=here, other=0.0), here
            )
            stay += _drop_impossible(
                tl.load(alpha_ptr + source, mask=here, other=0.0), here
            )
            move = _drop_impossible(
                tl.load(label_ptr + cell - 1, mask=before, other=0.0), before
            )
            move += _drop_impossible(
                tl.load(
                    duration_ptr + (cell - 1) * count + index, mask=before, other=0.0
                ),
                before,
            )
            move += _drop_impossible(
                tl.load(alpha_ptr + source - 1, mask=before, other=0.0), before
            )
            arrival = _add_log_probs(arrival, _add_log_probs(stay, move))

        # Labels of duration 0 chain within the frame, except after the end.
        chains = entered & (frame < frames) & (zero_index >= 0)
        cell = row + frame * positions + position - 1
        enter = _drop_impossible(
            tl.load(label_ptr + cell, mask=chains, other=0.0), chains
        )
        enter += _drop_impossible(
            tl.load(
                duration_ptr + cell * count + tl.maximum(zero_index, 0),
                mask=chains,
                other=0.0,
            ),
            chains,
        )
        _, alpha = tl.associative_scan((enter, arrival), 0, _compose_maps)
        tl.store(
            alpha_ptr + alpha_row + frame * positions + position, alpha, mask=inside
        )

    tl.store(total_ptr + utterance, tl.sum(tl.where(position == labels, alpha, 0.0), 0))


@triton.jit
def _run_backward_kernel(
    blank_ptr,
    label_ptr,
    duration_ptr,
    value_ptr,
    frame_ptr,
    length_ptr,
    beta_ptr,
    max_frames,
    positions,
    count,
    BLOCK: tl.constexpr,
):
    """TDT backward recursion of one utterance per program.

    Writes ``beta`` (B, T + 1, U + 1) from the last frame to the first. Emissions
    that would land after the last frame are dropped, so every path ends exactly
    there.

    """
    utterance = tl.program_id(0).to(tl.int64)
    frames = tl.load(frame_ptr + utterance)
    labels = tl.load(length_ptr + utterance)
    position = tl.arange(0, BLOCK)
    inside = position < positions
    has_label = position < positions - 1
    row = utterance * max_frames * positions
    beta_row = utterance * (max_frames + 1) * positions

    beta = tl.where(position == labels, 0.0, _IMPOSSIBLE).to(tl.float64)
    tl.store(beta_ptr + beta_row + frames * positions + position, beta, mask=inside)
    for step in range(0, frames):
        frame = frames - 1 - step
        cell = row + frame * positions + position
        blank = _drop_impossible(
            tl.load(blank_ptr + cell, mask=inside, other=0.0), inside
        )
        label = _drop_impossible(
            tl.load(label_ptr + cell, mask=has_label, other=0.0), has_label
        )
        leave = tl.full([BLOCK], -1e30, tl.float64)
        chain = tl.full([BLOCK], -1e30, tl.float64)
        for index in range(0, count):
            duration_frames = tl.load(value_ptr + index)
            duration = _drop_impossible(
                tl.load(duration_ptr + cell * count + index, mask=inside, other=0.0),
                inside,
            )
            # An emission that would pass the last frame is dropped.
            lands = (duration_frames > 0) & (frame + duration_frames <= frames)
            here = inside & lands
            ahead = has_label & lands
            target = (
                beta_row
                + tl.minimum(frame + duration_frames, frames) * positions
                + position
            )
            stay = blank + duration
            stay += _drop_impossible(
                tl.load(beta_ptr + target, mask=here, other=0.0), here
            )
            move = label + duration
            move += _drop_impossible(
                tl.load(beta_ptr + target + 1, mask=ahead, other=0.0), ahead
            )
            leave = _add_log_probs(leave, _add_log_probs(stay, move))
            chain = tl.where(duration_frames == 0, label + duration, chain)
        # beta[u] = logadd(beta[u + 1] + chain[u], leave[u]), from the last u.
        _, beta = tl.associative_scan((chain, leave), 0, _compose_maps, reverse=True)
        tl.store(beta_ptr + beta_row + frame * positions + position, beta, mask=inside)


class _TDTLogLikelihood(torch.autograd.Function):
    """Autograd wrapper of the two TDT kernels.

    Gradients are the arc posteriors, summed over durations for the tokens.
    """

    @staticmethod
    def forward(ctx, blank, label, duration, values, frame_lengths, label_lengths):
        batch, frames, positions = blank.shape
        blank = blank.contiguous()
        # One column more, so that the three inputs share their layout.
        label = torch.nn.functional.pad(label, (0, 1)).contiguous()
        duration = duration.contiguous()
        frame_lengths = frame_lengths.int().contiguous()
        label_lengths = label_lengths.int().contiguous()
        values = torch.tensor(values, dtype=torch.int32, device=blank.device)
        zero_index = int((values == 0).nonzero()[0]) if (values == 0).any() else -1
        block = 1 << (positions - 1).bit_length()
        alpha = blank.new_full(
            (batch, frames + 1, positions), _IMPOSSIBLE.value, dtype=torch.float64
        )
        total = alpha.new_zeros(batch)
        with use_device(blank.device):
            _run_forward_kernel[(batch,)](
                blank,
                label,
                duration,
                values,
                frame_lengths,
                label_lengths,
                alpha,
                total,
                frames,
                positions,
                len(values),
                zero_index,
                BLOCK=block,
            )

        time = torch.arange(frames, device=blank.device)[None, :, None]
        position = torch.arange(positions, device=blank.device)[None, None, :]
        inside = (time < frame_lengths[:, None, None]) & (
            position <= label_lengths[:, None, None]
        )
        has_label = inside & (position < label_lengths[:, None, None])
        has_nan = (blank.isnan() | duration.isnan().any(-1)) & inside
        has_nan = (has_nan | (label.isnan() & has_label)).flatten(1).any(1)
        total = total.masked_fill(has_nan, float("nan"))
        ctx.masks = (inside, has_label)
        ctx.save_for_backward(
            blank, label, duration, values, frame_lengths, label_lengths, alpha, total
        )
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        blank, label, duration, values, frame_lengths, label_lengths, alpha, total = (
            ctx.saved_tensors
        )
        inside, has_label = ctx.masks
        batch, frames, positions = blank.shape
        block = 1 << (positions - 1).bit_length()
        beta = alpha.new_full((batch, frames + 1, positions), _IMPOSSIBLE.value)
        with use_device(blank.device):
            _run_backward_kernel[(batch,)](
                blank,
                label,
                duration,
                values,
                frame_lengths,
                label_lengths,
                beta,
                frames,
                positions,
                len(values),
                BLOCK=block,
            )

        # Posterior of each arc: alpha * arc * beta / total. It is 0 for every
        # arc of an utterance that has no path, and NaN where the input had NaN.
        scale = total[:, None, None]
        has_path = scale > _IMPOSSIBLE.value / 2
        is_nan = scale.isnan()
        grad = grad[:, None, None]
        before = alpha[:, :frames]
        longest = int(values.max())
        # Frames past the end, where no emission may land.
        after = torch.nn.functional.pad(
            beta, (0, 1, 0, longest), value=_IMPOSSIBLE.value
        )

        def compute_posterior(log_weight, used):
            value = torch.where(used & has_path, (log_weight - scale).exp(), 0.0)
            return grad * value.masked_fill(used & is_nan, float("nan"))

        blank_grad = torch.zeros_like(before)
        label_grad = torch.zeros_like(before)
        duration_grad = []
        for index, duration_frames in enumerate(values.tolist()):
            leaving = before + duration[..., index].double()
            landing = after[:, duration_frames : duration_frames + frames]
            moved = compute_posterior(leaving + label + landing[:, :, 1:], has_label)
            label_grad += moved
            if duration_frames > 0:
                stayed = compute_posterior(leaving + blank + landing[:, :, :-1], inside)
                blank_grad += stayed
                moved = moved + stayed
            duration_grad.append(moved)
        return (
            blank_grad.to(blank.dtype),
            label_grad[:, :, :-1].to(label.dtype),
            torch.stack(duration_grad, dim=-1).to(duration.dtype),
            None,
            None,
            None,
        )


def compute_tdt_log_likelihood(
    blank: torch.Tensor,
    label: torch.Tensor,
    duration: torch.Tensor,
    durations: Sequence[int],
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
) -> torch.Tensor:
    """Compute the TDT log-likelihood of each utterance, with its gradient.

    Args:
        blank: Token log-probability of blank at ``(t, u)``. (B, T, U + 1)
        label: Token log-probability of the next label at ``(t, u)``. (B, T, U)
        duration: Log-probability of each duration at ``(t, u)``.
            (B, T, U + 1, D)
        durations: The ``D`` distinct, non-negative durations in frames. Blank
            cannot take duration 0.
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)

    Returns:
        (B,) in float64. Paths end exactly at the last frame. A log-probability
        of ``-inf``, or at or below ``-1e30``, is an impossible transition: an
        utterance with no path gets a value near ``-1e30`` and gradients of 0.
        NaN anywhere in the part of the inputs that an utterance uses makes its
        value and gradients NaN.

    Raises:
        ValueError: If the shapes, the durations or a length do not fit. The
            kernels would otherwise read outside the inputs without an error.

    Examples:
        >>> x = torch.zeros(1, 2, 2).cuda()  # doctest: +SKIP
        >>> compute_tdt_log_likelihood(  # doctest: +SKIP
        ...     x, x[:, :, :1], x[..., None], [1], torch.tensor([2]).cuda(),
        ...     torch.tensor([1]).cuda(),
        ... ).shape
        torch.Size([1])

    """
    batch, frames, positions = blank.shape
    durations = [int(d) for d in durations]
    if not durations or len(set(durations)) != len(durations) or min(durations) < 0:
        raise ValueError(f"Invalid durations: {durations}")
    if label.shape != (batch, frames, positions - 1) or duration.shape != (
        batch,
        frames,
        positions,
        len(durations),
    ):
        raise ValueError(
            f"Shapes: blank {tuple(blank.shape)}, label {tuple(label.shape)}, "
            f"duration {tuple(duration.shape)} for {len(durations)} durations"
        )
    for name, lengths, limit in [
        ("frame_lengths", frame_lengths, frames),
        ("label_lengths", label_lengths, positions - 1),
    ]:
        if lengths.shape != (batch,) or not (
            0 <= int(lengths.min()) and int(lengths.max()) <= limit
        ):
            raise ValueError(f"{name} must be {batch} values in [0, {limit}]")
    return _TDTLogLikelihood.apply(
        blank, label, duration, tuple(durations), frame_lengths, label_lengths
    )
