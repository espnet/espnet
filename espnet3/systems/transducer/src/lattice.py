"""Forward recursion over the transducer lattice, shared by RNN-T and TDT.

A state ``(t, u)`` means "at frame ``t`` with ``u`` labels emitted". Every
emission moves ``d`` frames ahead, where ``d`` comes from a duration set; a
label also increases ``u`` by one. RNN-T is the special case in which blank
moves one frame and a label moves none.
"""

from typing import Sequence

import torch

# Log-probability of an impossible transition. Finite, so that gradients of
# logsumexp over unreachable states stay defined.
LOG_ZERO = -1e30

# The closed form of the chain within a frame subtracts a running sum of label
# weights and adds it back. In float64 that is exact enough only while the sum
# stays far below 1e16.
_CLOSED_FORM_LIMIT = 1e9


def closed_form_is_safe(weight: torch.Tensor) -> bool:
    """Tell whether :func:`chain_within_frame` may use its closed form.

    Args:
        weight: Label weights whose last dimension is the label position.

    Returns:
        False if a sum of magnitudes along that dimension is too large (an
        impossible label, for example) or NaN.

    """
    if weight.numel() == 0:
        return True
    return bool(weight.abs().sum(-1).max() < _CLOSED_FORM_LIMIT)


def chain_within_frame(
    arrival: torch.Tensor, weight: torch.Tensor, closed_form: bool
) -> torch.Tensor:
    """Let labels that do not advance the frame chain along the positions.

    Solves ``alpha[u] = logadd(arrival[u], alpha[u - 1] + weight[u - 1])``
    without a loop over ``u``.

    Args:
        arrival: Log-weight that reaches each position from earlier frames.
            (B, S)
        weight: Log-weight of the label from position ``u`` to ``u + 1``, at
            or above ``LOG_ZERO``. (B, S - 1)
        closed_form: Use ``total + logcumsumexp(arrival - total)``, with
            ``total`` the running sum of ``weight``. It is the faster form but
            needs :func:`closed_form_is_safe`. Otherwise every position is the
            map ``x -> logadd(x + m, c)`` and the maps are composed by
            doubling, which subtracts nothing.

    Returns:
        ``alpha``. (B, S)

    """
    batch, size = arrival.shape
    if closed_form:
        total = torch.cat([weight.new_zeros(batch, 1), weight.cumsum(1)], dim=1)
        return total + torch.logcumsumexp(arrival - total, dim=1)
    m = torch.cat([weight.new_full((batch, 1), LOG_ZERO), weight], dim=1)
    c = arrival
    shift = 1
    while shift < size:
        # Compose the map of the `shift` positions before with this one.
        earlier_c = torch.nn.functional.pad(c[:, :-shift], (shift, 0), value=LOG_ZERO)
        earlier_m = torch.nn.functional.pad(m[:, :-shift], (shift, 0))
        c = torch.logaddexp(earlier_c + m, c).clamp(min=LOG_ZERO)
        m = earlier_m + m
        shift *= 2
    return c


def lattice_log_likelihood(
    blank_weights: torch.Tensor,
    label_weights: torch.Tensor,
    durations: Sequence[int],
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
) -> torch.Tensor:
    """Sum the probabilities of all paths from ``(0, 0)`` to ``(T, U)``.

    Args:
        blank_weights: Log-probability of blank with each duration.
            (B, T, U + 1, D). Entries for duration 0 are ignored, because a
            blank that does not advance is not allowed.
        label_weights: Log-probability of emitting label ``u + 1`` from ``u``
            with each duration. (B, T, U, D)
        durations: The ``D`` distinct, non-negative durations in frames.
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)

    Returns:
        Log-likelihood of each utterance. (B,) Paths must end exactly at frame
        ``T``; an emission that would jump past it is dropped. A weight of
        ``-inf``, or below ``LOG_ZERO``, counts as ``LOG_ZERO``, and an
        utterance with no path gets a value near ``LOG_ZERO``.

    Raises:
        ValueError: If the shapes or the durations are inconsistent.

    """
    batch, frames, states, size = blank_weights.shape
    durations = list(durations)
    if len(durations) != size or len(set(durations)) != size or min(durations) < 0:
        raise ValueError(f"Invalid durations for {size} outputs: {durations}")
    if label_weights.shape != (batch, frames, states - 1, size):
        raise ValueError(
            f"label_weights {tuple(label_weights.shape)} does not match "
            f"blank_weights {tuple(blank_weights.shape)}"
        )

    blank_weights = blank_weights.double().clamp(min=LOG_ZERO)
    label_weights = label_weights.double().clamp(min=LOG_ZERO)
    if 0 in durations:
        chained_weights = label_weights[..., durations.index(0)]
        closed_form = closed_form_is_safe(chained_weights)
    unreachable = blank_weights.new_full((batch, 1), LOG_ZERO)
    start = blank_weights.new_full((batch, states), LOG_ZERO)
    start[:, 0] = 0.0

    alphas = []
    for t in range(frames + 1):
        # Arrivals from earlier frames.
        arrivals = [start] if t == 0 else []
        for index, duration in enumerate(durations):
            if duration == 0 or duration > t:
                continue
            previous, s = alphas[t - duration], t - duration
            arrivals.append(previous + blank_weights[:, s, :, index])
            arrivals.append(
                torch.cat(
                    [unreachable, previous[:, :-1] + label_weights[:, s, :, index]],
                    dim=1,
                )
            )
        if arrivals:
            alpha = torch.logsumexp(torch.stack(arrivals), dim=0)
        else:
            alpha = blank_weights.new_full((batch, states), LOG_ZERO)

        # Labels of duration 0 chain within a frame.
        if 0 in durations and t < frames:
            chained = chain_within_frame(alpha, chained_weights[:, t], closed_form)
            alpha = torch.where((t < frame_lengths)[:, None], chained, alpha)
        alphas.append(alpha)

    index = torch.arange(batch, device=blank_weights.device)
    return torch.stack(alphas)[frame_lengths, index, label_lengths]
