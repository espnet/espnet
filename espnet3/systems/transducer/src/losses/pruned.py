"""Pruned RNN-T loss (the idea of Kuang et al., 2022, arXiv:2206.13236).

A simple joiner, which adds an encoder and a decoder projection, gives the
occupancy of every lattice state cheaply. The joint network is then evaluated
only on a band of ``prune_range`` label positions per frame.

This is not k2's implementation: the band is chosen by the rule in
:func:`prune_ranges`, and the simple loss has no smoothing.

With ``kernels`` the two lattices and the normalizer of the simple joiner run
on the Triton kernels, the simple joiner is built a few frames at a time, and
the band is evaluated in tiles, as in :class:`FlashRNNTLoss`.
"""

from typing import Sequence

import torch
from torch.utils.checkpoint import checkpoint

from espnet3.systems.transducer.src.kernels import kernels_available
from espnet3.systems.transducer.src.lattice import (
    LOG_ZERO,
    chain_within_frame,
    closed_form_is_safe,
    lattice_log_likelihood,
)
from espnet3.systems.transducer.src.losses.base import LossInput, TransducerLoss
from espnet3.systems.transducer.src.losses.memory import joint_log_probs


def prune_ranges(
    occupancy: torch.Tensor,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Choose the first label position of the band on every frame.

    Each frame takes the ``size`` consecutive positions with the largest total
    occupancy, then the starts are limited so that a path still exists: they
    begin at 0, never decrease, grow by less than ``size`` per frame and end
    with ``U`` inside the band.

    Args:
        occupancy: Posterior of each state. (B, T, U + 1)
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)
        size: Width of the band, at least 2 and at most ``U + 1``.

    Returns:
        Start of the band. (B, T)

    """
    scores = torch.nn.functional.pad(occupancy, (1, 0)).cumsum(-1)
    best = (scores[..., size:] - scores[..., :-size]).argmax(-1)

    final = (label_lengths - size + 1).clamp(min=0)
    starts = [torch.zeros_like(final)]
    for t in range(1, occupancy.size(1)):
        # The smallest start from which the final one can still be reached.
        needed = final - (frame_lengths - 1 - t).clamp(min=0) * (size - 1)
        low = torch.maximum(starts[-1], needed)
        high = torch.minimum(starts[-1] + size - 1, final)
        starts.append(torch.minimum(torch.maximum(best[:, t], low), high))
    return torch.stack(starts, dim=1)


def band_positions(
    starts: torch.Tensor,
    size: int,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
    positions: int,
):
    """List the lattice positions ``(b, t, u)`` of the band of each utterance.

    Args:
        starts: First label position of the band on each frame. (B, T)
        size: Width of the band.
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)
        positions: Label positions of the padded batch, ``U + 1``.

    Returns:
        Three index tensors of shape (N,).

    """
    time = torch.arange(starts.size(1), device=starts.device)[None, :, None]
    position = torch.arange(positions, device=starts.device)[None, None, :]
    start = starts[:, :, None]
    band = (
        (position >= start)
        & (position < start + size)
        & (position <= label_lengths[:, None, None])
        & (time < frame_lengths[:, None, None])
    )
    return band.nonzero(as_tuple=True)


def banded_log_likelihood(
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
    closed_form = closed_form_is_safe(label[:, :, :-1])
    batch, frames, size = blank.shape
    position = torch.arange(size, device=blank.device)
    arrival = blank.new_full((batch, size), LOG_ZERO)
    arrival[:, 0] = 0.0

    ends = []
    for t in range(frames):
        # Labels chain within the frame; see lattice_log_likelihood.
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


def _log_normalizer(am: torch.Tensor, lm: torch.Tensor, max_rows: int) -> torch.Tensor:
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


class PrunedRNNTLoss(TransducerLoss):
    """Simple joiner loss plus RNN-T loss of the joint network on a band.

    Args:
        prune_range: Label positions kept per frame. It is widened when a batch
            has more than ``prune_range - 1`` labels per frame.
        simple_loss_scale: Weight of the simple joiner loss after warm-up.
        warmup_steps: Training steps over which the pruned loss grows from 0.1
            to 1 and the simple loss falls from 1 to ``simple_loss_scale``.
        weight: Factor of this loss in the training objective.
        max_joint_rows: Rows of vocabulary size held together: lattice
            positions of the simple joiner and, with ``kernels``, frames of its
            encoder projection and positions of the joint network. Lower it as
            the vocabulary grows.
        kernels: Use the Triton kernels. Needs ``triton`` and a CUDA device.

    Raises:
        ValueError: If ``prune_range`` is below 2 or ``max_joint_rows`` below 1.

    """

    def __init__(
        self,
        prune_range: int = 5,
        simple_loss_scale: float = 0.5,
        warmup_steps: int = 0,
        weight: float = 1.0,
        max_joint_rows: int = 25000,
        kernels: bool = False,
    ):
        """Store the arguments."""
        super().__init__(weight)
        if prune_range < 2:
            raise ValueError(f"prune_range must be at least 2: {prune_range}")
        if max_joint_rows < 1:
            raise ValueError(f"max_joint_rows must be positive: {max_joint_rows}")
        self.prune_range = prune_range
        self.max_joint_rows = max_joint_rows
        self.kernels = kernels
        self.simple_loss_scale = simple_loss_scale
        self.warmup_steps = warmup_steps
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def build(self, encoder_size: int, decoder_size: int, vocab_size: int) -> None:
        """Create the projections of the simple joiner."""
        self.encoder_projection = torch.nn.Linear(encoder_size, vocab_size)
        self.decoder_projection = torch.nn.Linear(decoder_size, vocab_size)

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Return the scaled sum of the simple and the pruned loss."""
        frame_lengths, label_lengths = inputs.encoder_out_lens, inputs.target_lens
        decoder_out = inputs.decoder_out()
        batch, frames = inputs.encoder_out.shape[:2]
        positions = decoder_out.size(1)
        targets = inputs.targets
        if self.kernels:
            if not kernels_available(decoder_out.device):
                raise RuntimeError(f"Triton kernels cannot run on {decoder_out.device}")
            blank, label = self._simple_joiner_in_chunks(inputs, decoder_out)
        else:
            am = self.encoder_projection(inputs.encoder_out).float()
            lm = self.decoder_projection(decoder_out).float()
            normalizer = _log_normalizer(am, lm, self.max_joint_rows)
            blank = am[:, :, None, 0] + lm[:, None, :, 0] - normalizer
            label = (
                am.gather(2, targets[:, None].expand(batch, frames, targets.size(1)))
                + lm[:, :-1].gather(2, targets[:, :, None]).squeeze(2)[:, None]
                - normalizer[:, :, :-1]
            )
        if self.kernels:
            # Imported here: only this setting needs triton.
            from espnet3.systems.transducer.src.kernels.lattice import (
                rnnt_log_likelihood,
            )

            def log_likelihood(blank, label):
                return rnnt_log_likelihood(blank, label, frame_lengths, label_lengths)

        else:

            def log_likelihood(blank, label):
                return lattice_log_likelihood(
                    torch.stack([torch.full_like(blank, LOG_ZERO), blank], dim=-1),
                    torch.stack([label, torch.full_like(label, LOG_ZERO)], dim=-1),
                    (0, 1),
                    frame_lengths,
                    label_lengths,
                )

        simple = log_likelihood(blank, label)

        # The occupancy of a state is the gradient of the log-likelihood with
        # respect to the two arcs leaving it.
        if torch.is_grad_enabled():
            occupancy, label_grad = torch.autograd.grad(
                simple.sum(), (blank, label), retain_graph=True
            )
        else:
            with torch.enable_grad():
                leaves = (
                    blank.detach().requires_grad_(),
                    label.detach().requires_grad_(),
                )
                occupancy, label_grad = torch.autograd.grad(
                    log_likelihood(*leaves).sum(), leaves
                )
        occupancy = occupancy.clone()
        occupancy[:, :, :-1] += label_grad

        needed = int((label_lengths / frame_lengths).ceil().max()) + 1
        size = min(max(self.prune_range, needed), positions)
        size = max(size, min(2, positions))
        starts = prune_ranges(occupancy, frame_lengths, label_lengths, size)
        pruned = self._pruned_log_likelihood(inputs, decoder_out, starts, size)

        progress = 1.0
        if self.warmup_steps > 0:
            progress = min(self.steps.item() / self.warmup_steps, 1.0)
            if self.training:
                self.steps += 1
        pruned_scale = 0.1 + 0.9 * progress
        simple_scale = 1.0 - progress * (1.0 - self.simple_loss_scale)
        return -(simple_scale * simple + pruned_scale * pruned).mean()

    def _pruned_log_likelihood(self, inputs, decoder_out, starts, size):
        """Return the log-likelihood of the joint network on the band, (B,)."""
        if self.kernels:
            return self._tiled_band(inputs, decoder_out, starts, size)
        targets = inputs.targets
        frame_lengths, label_lengths = inputs.encoder_out_lens, inputs.target_lens
        batch = starts.size(0)
        band = starts[:, :, None] + torch.arange(size, device=starts.device)
        # Joint network on the band only: (B, T, S, V)
        batch_index = torch.arange(batch, device=starts.device)[:, None, None]
        logits = inputs.joint_network(
            inputs.encoder_out.unsqueeze(2), decoder_out[batch_index, band]
        )[..., : inputs.vocab_size]
        log_probs = logits.float().log_softmax(-1)
        next_label = torch.nn.functional.pad(targets, (0, 1))[batch_index, band]
        return banded_log_likelihood(
            log_probs[..., 0],
            log_probs.gather(3, next_label[..., None]).squeeze(3),
            starts,
            frame_lengths,
            label_lengths,
        )

    def _simple_joiner_in_chunks(self, inputs, decoder_out):
        """Blank and label log-probabilities of the simple joiner.

        The encoder projection, (B, T, V), is the largest tensor of this loss.
        It is built for a few frames at a time, normalized by a kernel that
        never forms ``am + lm``, and built again in the backward pass.
        """
        from espnet3.systems.transducer.src.kernels.simple import (
            simple_log_normalizer,
        )

        targets = inputs.targets
        batch, labels = targets.shape
        lm = self.decoder_projection(decoder_out).float()
        # The normalizer of each chunk, kept for when checkpoint runs the chunk
        # again to rebuild its graph: (B, t, U + 1) is small.
        known = {}

        def chunk(index, encoder_out, lm):
            am = self.encoder_projection(encoder_out).float()
            normalizer = simple_log_normalizer(am, lm, known.get(index))
            known[index] = normalizer.detach()
            blank = am[:, :, None, 0] + lm[:, None, :, 0] - normalizer
            label = (
                am.gather(2, targets[:, None].expand(batch, am.size(1), labels))
                + lm[:, :-1].gather(2, targets[:, :, None]).squeeze(2)[:, None]
                - normalizer[:, :, :-1]
            )
            return blank, label

        frames_per_chunk = max(1, self.max_joint_rows // batch)
        outputs = [
            checkpoint(chunk, index, encoder_out, lm, use_reentrant=False)
            for index, encoder_out in enumerate(
                inputs.encoder_out.split(frames_per_chunk, dim=1)
            )
        ]
        return tuple(torch.cat(parts, dim=1) for parts in zip(*outputs))

    def _tiled_band(self, inputs, decoder_out, starts, size):
        """Banded log-likelihood using the Flash tiles and the lattice kernel.

        The band is written into a full lattice in which every path that leaves
        it has probability zero, so no banded kernel is needed: blank is
        impossible outside the band and where the next frame's band starts
        later. Label weights outside the band are 0, which only feeds states
        that can no longer advance.
        """
        from espnet3.systems.transducer.src.kernels.lattice import (
            rnnt_log_likelihood,
        )

        frame_lengths, label_lengths = inputs.encoder_out_lens, inputs.target_lens
        batch, frames = starts.shape
        positions = decoder_out.size(1)
        time = torch.arange(frames, device=starts.device)[None, :]
        # Start of the next frame's band; the last frame keeps its own.
        following = torch.cat([starts[:, 1:], starts[:, -1:]], dim=1)
        following = torch.where(time + 1 < frame_lengths[:, None], following, starts)

        b, t, u = band_positions(starts, size, frame_lengths, label_lengths, positions)
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[b, u]
        blank_values, label_values = joint_log_probs(
            inputs.joint_network,
            inputs.joint_network.lin_enc(inputs.encoder_out),
            inputs.joint_network.lin_dec(decoder_out),
            b,
            t,
            u,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
            True,
        )
        blank = blank_values.new_full((batch, frames, positions), LOG_ZERO)
        label = blank_values.new_zeros((batch, frames, positions))
        stays = u >= following[b, t]
        blank[b[stays], t[stays], u[stays]] = blank_values[stays]
        label[b, t, u] = label_values
        return rnnt_log_likelihood(
            blank, label[:, :, :-1], frame_lengths, label_lengths
        )


class PrunedTDTLoss(PrunedRNNTLoss):
    """Simple joiner loss plus TDT loss of the joint network on a band.

    The band is chosen as in :class:`PrunedRNNTLoss`: the simple joiner
    predicts tokens only and its lattice is the RNN-T one. The joint network,
    which also predicts durations, is evaluated on the band, and the TDT
    lattice runs with every state outside the band made a dead end. No paper
    describes this combination; it is not validated by training.

    The joint network is always evaluated in tiles. With ``kernels`` the
    normalization and the lattices run on the Triton kernels.

    Args:
        durations: Durations in encoder frames. Must contain 0 and 1, so that
            every RNN-T path, and with it a path inside the band, exists.
        sigma: Logit under-normalization: subtracted from the token
            log-probabilities of the joint network during training.
        omega: Probability of using the RNN-T loss on the token logits of the
            band for a training batch. Validation always uses TDT.
        prune_range: See :class:`PrunedRNNTLoss`.
        simple_loss_scale: See :class:`PrunedRNNTLoss`.
        warmup_steps: See :class:`PrunedRNNTLoss`.
        weight: Factor of this loss in the training objective.
        max_joint_rows: See :class:`PrunedRNNTLoss`.
        kernels: Use the Triton kernels. Needs ``triton`` and a CUDA device.

    Raises:
        ValueError: If an argument is out of range.

    """

    def __init__(
        self,
        durations: Sequence[int] = (0, 1, 2, 3, 4),
        sigma: float = 0.05,
        omega: float = 0.0,
        prune_range: int = 5,
        simple_loss_scale: float = 0.5,
        warmup_steps: int = 0,
        weight: float = 1.0,
        max_joint_rows: int = 25000,
        kernels: bool = False,
    ):
        """Validate and store the arguments."""
        super().__init__(
            prune_range,
            simple_loss_scale,
            warmup_steps,
            weight,
            max_joint_rows,
            kernels,
        )
        durations = [int(d) for d in durations]
        if not {0, 1} <= set(durations) or min(durations) < 0:
            raise ValueError(f"durations must be >= 0 and contain 0 and 1: {durations}")
        if len(set(durations)) != len(durations):
            raise ValueError(f"durations must be distinct: {durations}")
        if not 0.0 <= omega <= 1.0:
            raise ValueError(f"omega must be in [0, 1]: {omega}")
        self.durations = durations
        self.sigma = sigma
        self.omega = omega
        self.extra_outputs = len(durations)

    def _pruned_log_likelihood(self, inputs, decoder_out, starts, size):
        """Return the TDT log-likelihood of the joint network on the band."""
        if self.training and self.omega > 0 and torch.rand(()).item() < self.omega:
            return super()._pruned_log_likelihood(inputs, decoder_out, starts, size)

        lengths = (inputs.encoder_out_lens, inputs.target_lens)
        batch, frames = starts.shape
        positions = decoder_out.size(1)
        b, t, u = band_positions(starts, size, *lengths, positions)
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[b, u]
        blank_values, label_values, duration_values = joint_log_probs(
            inputs.joint_network,
            inputs.joint_network.lin_enc(inputs.encoder_out),
            inputs.joint_network.lin_dec(decoder_out),
            b,
            t,
            u,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
            self.kernels,
            extra_outputs=len(self.durations),
        )
        if self.training:
            blank_values = blank_values - self.sigma
            label_values = label_values - self.sigma
        # Nothing leaves a state outside the band, so a path that enters one
        # cannot reach the end.
        blank = blank_values.new_full((batch, frames, positions), LOG_ZERO)
        label = blank.clone()
        duration = blank_values.new_zeros(batch, frames, positions, len(self.durations))
        blank[b, t, u] = blank_values
        label[b, t, u] = label_values
        duration[b, t, u] = duration_values
        label = label[:, :, :-1]

        if self.kernels:
            # Imported here: only this setting needs triton.
            from espnet3.systems.transducer.src.kernels.tdt import tdt_log_likelihood

            return tdt_log_likelihood(blank, label, duration, self.durations, *lengths)
        return lattice_log_likelihood(
            blank[..., None] + duration,
            label[..., None] + duration[:, :, :-1],
            self.durations,
            *lengths,
        )
