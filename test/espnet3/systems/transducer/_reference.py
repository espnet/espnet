"""Losses in plain PyTorch, the reference of the Triton kernels.

The library computes the transducer losses only with the kernels, which need a
GPU. These implementations run on CPU: enumeration checks them, the kernels are
checked against them, and tests of everything around a loss use them.
"""

from typing import Sequence

import torch
from torch.utils.checkpoint import checkpoint

from espnet3.systems.transducer.src.kernels import LOG_ZERO
from espnet3.systems.transducer.src.losses.base import LossInput
from espnet3.systems.transducer.src.losses.k2_pruning import smooth_simple_log_probs
from espnet3.systems.transducer.src.losses.pruned import (
    PrunedRNNTLoss,
    PrunedTDTLoss,
    list_band_positions,
)
from espnet3.systems.transducer.src.losses.rnnt import RNNTLoss
from espnet3.systems.transducer.src.losses.tdt import TDTLoss

# The closed form of the chain within a frame subtracts a running sum of label
# weights and adds it back. In float64 that is exact enough only while the sum
# stays far below 1e16.
_CLOSED_FORM_LIMIT = 1e9


def is_closed_form_safe(weight: torch.Tensor) -> bool:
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
            needs :func:`is_closed_form_safe`. Otherwise every position is the
            map ``x -> logadd(x + m, c)`` and the maps are composed by
            doubling, which subtracts nothing.

    Returns:
        ``alpha``. (B, S)

    """
    batch, size = arrival.shape
    if closed_form:
        running = torch.cat([weight.new_zeros(batch, 1), weight.cumsum(1)], dim=1)
        return running + torch.logcumsumexp(arrival - running, dim=1)
    carried = torch.cat([weight.new_full((batch, 1), LOG_ZERO), weight], dim=1)
    offset = arrival
    shift = 1
    while shift < size:
        # Compose the map of the `shift` positions before with this one.
        earlier_offset = torch.nn.functional.pad(
            offset[:, :-shift], (shift, 0), value=LOG_ZERO
        )
        earlier_weight = torch.nn.functional.pad(carried[:, :-shift], (shift, 0))
        offset = torch.logaddexp(earlier_offset + carried, offset).clamp(min=LOG_ZERO)
        carried = earlier_weight + carried
        shift *= 2
    return offset


def compute_lattice_log_likelihood(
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
        closed_form = is_closed_form_safe(chained_weights)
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
            previous, source = alphas[t - duration], t - duration
            arrivals.append(previous + blank_weights[:, source, :, index])
            arrivals.append(
                torch.cat(
                    [
                        unreachable,
                        previous[:, :-1] + label_weights[:, source, :, index],
                    ],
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


def compute_banded_log_likelihood(
    blank: torch.Tensor,
    label: torch.Tensor,
    starts: torch.Tensor,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
) -> torch.Tensor:
    """RNN-T forward recursion restricted to a band of label positions.

    Args:
        blank: Log-probability of blank at position ``starts + i``. (B, T, S)
        label: Log-probability of the next label there. (B, T, S)
        starts: First label position of the band on each frame. (B, T)
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)

    Returns:
        Log-likelihood of the paths inside the band. (B,)

    """
    blank = blank.double().clamp(min=LOG_ZERO)
    label = label.double().clamp(min=LOG_ZERO)
    closed_form = is_closed_form_safe(label[:, :, :-1])
    batch, frames, size = blank.shape
    position = torch.arange(size, device=blank.device)
    arrival = blank.new_full((batch, size), LOG_ZERO)
    arrival[:, 0] = 0.0

    ends = []
    for t in range(frames):
        # Labels chain within the frame; see compute_lattice_log_likelihood.
        alpha = chain_within_frame(arrival, label[:, t, :-1], closed_form)
        # Blank moves to the next frame, whose band starts `shift` later.
        ends.append(alpha + blank[:, t])
        if t + 1 < frames:
            shift = (starts[:, t + 1] - starts[:, t]).clamp(min=0)
            source = position + shift[:, None]
            arrival = torch.where(
                source < size,
                ends[-1].gather(1, source.clamp(max=size - 1)),
                LOG_ZERO,
            )

    index = torch.arange(batch, device=blank.device)
    last = frame_lengths - 1
    return torch.stack(ends, dim=1)[index, last, label_lengths - starts[index, last]]


def _compute_log_normalizer(
    am: torch.Tensor, lm: torch.Tensor, max_rows: int
) -> torch.Tensor:
    """``logsumexp(am[t] + lm[u])`` over the vocabulary, for every ``(t, u)``.

    The ``(B, T, U + 1, V)`` sum is as large as the joint network output that
    pruning avoids, so it is built at most ``max_rows`` positions at a time
    (at least one frame) and recomputed in the backward pass instead of being
    kept.
    """

    def normalize(chunk, lm):
        return torch.logsumexp(chunk.unsqueeze(2) + lm.unsqueeze(1), dim=-1)

    return torch.cat(
        [
            checkpoint(normalize, chunk, lm, use_reentrant=False)
            for chunk in am.split(max(1, max_rows // (am.size(0) * lm.size(1))), dim=1)
        ],
        dim=1,
    )


def compute_rnnt_lattice(blank, label, frame_lengths, label_lengths):
    """RNN-T log-likelihood of blank (B, T, U + 1) and label (B, T, U) arcs."""
    return compute_lattice_log_likelihood(
        torch.stack([torch.full_like(blank, LOG_ZERO), blank], dim=-1),
        torch.stack([label, torch.full_like(label, LOG_ZERO)], dim=-1),
        (0, 1),
        frame_lengths,
        label_lengths,
    )


def compute_rnnt_loss(logits, targets, frame_lengths, label_lengths):
    """RNN-T loss of each utterance from the whole joint output (B, T, U + 1, V)."""
    log_probs = logits.float().log_softmax(dim=-1)
    batch, frames, _, _ = log_probs.shape
    index = targets[:, None, :, None].expand(batch, frames, targets.size(1), 1)
    label = log_probs[:, :, :-1].gather(3, index).squeeze(3)
    return -compute_rnnt_lattice(log_probs[..., 0], label, frame_lengths, label_lengths)


def compute_joint(inputs):
    """Joint logits of the whole lattice."""
    return inputs.joint_network(
        inputs.encoder_out.unsqueeze(2), inputs.compute_decoder_out().unsqueeze(1)
    )


def compute_tdt_loss(logits, inputs, durations, sigma):
    """Batch mean of the TDT loss from the whole joint output."""
    vocab = inputs.vocab_size
    lengths = (inputs.encoder_out_lens, inputs.target_lens)
    token = logits[..., :vocab].log_softmax(dim=-1) - sigma
    duration = logits[..., vocab:].log_softmax(dim=-1)
    batch, frames = token.shape[:2]
    index = inputs.targets[:, None, :, None].expand(
        batch, frames, inputs.targets.size(1), 1
    )
    blank = token[..., :1] + duration
    label = token[:, :, :-1].gather(3, index) + duration[:, :, :-1]
    return -compute_lattice_log_likelihood(blank, label, durations, *lengths).mean()


class ReferenceRNNTLoss(RNNTLoss):
    """:class:`RNNTLoss` over the whole joint output in PyTorch."""

    def forward(self, inputs: LossInput):
        """Return the batch mean."""
        logits = compute_joint(inputs)[..., : inputs.vocab_size]
        return compute_rnnt_loss(
            logits, inputs.targets, inputs.encoder_out_lens, inputs.target_lens
        ).mean()


class ReferenceTDTLoss(TDTLoss):
    """:class:`TDTLoss` over the whole joint output in PyTorch."""

    def forward(self, inputs: LossInput):
        """Return the batch mean of the TDT (or sampled RNN-T) loss."""
        use_rnnt = (
            self.training and self.omega > 0 and torch.rand(()).item() < self.omega
        )
        logits = compute_joint(inputs).float()
        if use_rnnt:
            return compute_rnnt_loss(
                logits[..., : inputs.vocab_size],
                inputs.targets,
                inputs.encoder_out_lens,
                inputs.target_lens,
            ).mean()
        sigma = self.sigma if self.training else 0.0
        return compute_tdt_loss(logits, inputs, self.durations, sigma)


def _compute_band_log_probs(inputs, decoder_out, starts, size):
    """Joint log-probabilities on the band (B, T, S, V + E) and its labels."""
    band = starts[:, :, None] + torch.arange(size, device=starts.device)
    batch_index = torch.arange(starts.size(0), device=starts.device)[:, None, None]
    logits = inputs.joint_network(
        inputs.encoder_out.unsqueeze(2), decoder_out[batch_index, band]
    )
    next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[batch_index, band]
    return logits, next_label


class ReferencePrunedRNNTLoss(PrunedRNNTLoss):
    """:class:`PrunedRNNTLoss` with the simple joiner and the band in PyTorch."""

    def _check_device(self, device):
        """Every device will do."""

    def _compute_simple_log_likelihood(
        self, blank, label, frame_lengths, label_lengths
    ):
        return compute_rnnt_lattice(blank, label, frame_lengths, label_lengths)

    def _run_simple_joiner(self, inputs, decoder_out):
        targets = inputs.targets
        batch, frames = inputs.encoder_out.shape[:2]
        am = self.encoder_projection(inputs.encoder_out).float()
        lm = self.decoder_projection(decoder_out).float()
        normalizer = _compute_log_normalizer(am, lm, self.max_joint_rows)
        blank = am[:, :, None, 0] + lm[:, None, :, 0] - normalizer
        label = (
            am.gather(2, targets[:, None].expand(batch, frames, targets.size(1)))
            + lm[:, :-1].gather(2, targets[:, :, None]).squeeze(2)[:, None]
            - normalizer[:, :, :-1]
        )
        if self.am_only_scale > 0 or self.lm_only_scale > 0:
            mean = lm.softmax(-1).mean(dim=(0, 1))
            blank, label = smooth_simple_log_probs(
                blank,
                label,
                am,
                lm,
                (mean + torch.finfo(mean.dtype).tiny).log(),
                targets,
                self.am_only_scale,
                self.lm_only_scale,
            )
        return blank, label

    def _compute_pruned_log_likelihood(self, inputs, decoder_out, starts, size):
        logits, next_label = _compute_band_log_probs(inputs, decoder_out, starts, size)
        log_probs = logits[..., : inputs.vocab_size].float().log_softmax(-1)
        return compute_banded_log_likelihood(
            log_probs[..., 0],
            log_probs.gather(3, next_label[..., None]).squeeze(3),
            starts,
            inputs.encoder_out_lens,
            inputs.target_lens,
        )


class ReferencePrunedTDTLoss(PrunedTDTLoss):
    """:class:`PrunedTDTLoss` with every part in PyTorch."""

    _check_device = ReferencePrunedRNNTLoss._check_device
    _compute_simple_log_likelihood = (
        ReferencePrunedRNNTLoss._compute_simple_log_likelihood
    )
    _run_simple_joiner = ReferencePrunedRNNTLoss._run_simple_joiner

    def _compute_pruned_log_likelihood(self, inputs, decoder_out, starts, size):
        if self.training and self.omega > 0 and torch.rand(()).item() < self.omega:
            return ReferencePrunedRNNTLoss._compute_pruned_log_likelihood(
                self, inputs, decoder_out, starts, size
            )
        lengths = (inputs.encoder_out_lens, inputs.target_lens)
        batch, frames = starts.shape
        positions = decoder_out.size(1)
        b, t, u = list_band_positions(starts, size, *lengths, positions)
        logits = compute_joint(
            LossInput(**{**vars(inputs), "compute_decoder_out": lambda: decoder_out})
        )[b, t, u].float()
        vocab = inputs.vocab_size
        log_probs = logits[:, :vocab].log_softmax(-1)
        sigma = self.sigma if self.training else 0.0
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[b, u]
        blank = log_probs.new_full((batch, frames, positions), LOG_ZERO)
        label = blank.clone()
        duration = log_probs.new_zeros(batch, frames, positions, len(self.durations))
        blank[b, t, u] = log_probs[:, 0] - sigma
        label[b, t, u] = log_probs.gather(1, next_label[:, None])[:, 0] - sigma
        duration[b, t, u] = logits[:, vocab:].log_softmax(-1)
        return compute_lattice_log_likelihood(
            blank[..., None] + duration,
            label[:, :, :-1, None] + duration[:, :, :-1],
            self.durations,
            *lengths,
        )
