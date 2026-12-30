"""Pruned RNN-T loss of Kuang et al., 2022 (arXiv:2206.13236), and its TDT form.

A simple joiner, which adds an encoder and a decoder projection, gives the
occupancy of every lattice state cheaply. The joint network is then evaluated
only on a band of ``prune_range`` label positions per frame.

The band is chosen, and the simple loss can be smoothed, as in k2
(:mod:`espnet3.systems.transducer.src.losses.k2_pruning`); k2 is not needed.

The two lattices and the normalizer of the simple joiner run on the Triton
kernels, the simple joiner is built a few frames at a time, and the band is
evaluated in tiles (:mod:`espnet3.systems.transducer.src.losses.joint`, which
also defines the shape symbols). ``S`` is the width of the band.
"""

from typing import Sequence, Tuple

import torch
from torch.utils.checkpoint import checkpoint

from espnet3.systems.transducer.src.kernels import LOG_ZERO, require_kernels
from espnet3.systems.transducer.src.losses.base import BaseTransducerLoss, LossInput
from espnet3.systems.transducer.src.losses.joint import (
    compute_joint_log_probs,
    discard_legacy_kernels_key,
)
from espnet3.systems.transducer.src.losses.k2_pruning import (
    choose_band_starts,
    smooth_simple_log_probs,
)


def list_band_positions(
    starts: torch.Tensor,
    size: int,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
    positions: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """List the lattice positions of the band of each utterance.

    Args:
        starts: First label position of the band on each frame. (B, T)
        size: Width of the band, ``S``.
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)
        positions: Label positions of the padded batch, ``U + 1``.

    Returns:
        Utterance, frame and label position of each listed position, (N,) each.

    Examples:
        >>> index = list_band_positions(
        ...     torch.tensor([[1]]), 2, torch.tensor([1]), torch.tensor([3]), 4
        ... )
        >>> [x.tolist() for x in index]
        [[0, 0], [0, 0], [1, 2]]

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


class PrunedRNNTLoss(BaseTransducerLoss):
    """Simple joiner loss plus RNN-T loss of the joint network on a band.

    Args:
        prune_range: Label positions kept per frame. It is widened when a batch
            has more than ``prune_range - 1`` labels per frame.
        simple_loss_scale: Weight of the simple joiner loss after warm-up.
        warmup_steps: Training steps over which the pruned loss grows from 0.1
            to 1 and the simple loss falls from 1 to ``simple_loss_scale``.
        weight: Factor of this loss in the training objective.
        max_joint_rows: Rows of vocabulary size held together: frames of the
            simple joiner's encoder projection and positions of the joint
            network. Lower it as the vocabulary grows.
        am_only_scale: Share of the simple loss given to a joiner that sees
            only the encoder, k2's smoothing.
        lm_only_scale: The same for one that sees only the prediction network.

    Raises:
        ValueError: If ``prune_range`` is below 2, ``max_joint_rows`` below 1,
            or a scale is negative or the two sum to more than 1.

    Examples:
        >>> loss = PrunedRNNTLoss(prune_range=5)
        >>> loss.build(encoder_size=8, decoder_size=4, vocab_size=10)
        >>> loss.encoder_projection.out_features
        10

    """

    def __init__(
        self,
        prune_range: int = 5,
        simple_loss_scale: float = 0.5,
        warmup_steps: int = 0,
        weight: float = 1.0,
        max_joint_rows: int = 25000,
        am_only_scale: float = 0.0,
        lm_only_scale: float = 0.0,
        **legacy,
    ):
        """Store the arguments."""
        super().__init__(weight)
        discard_legacy_kernels_key(legacy)
        if prune_range < 2:
            raise ValueError(f"prune_range must be at least 2: {prune_range}")
        if max_joint_rows < 1:
            raise ValueError(f"max_joint_rows must be positive: {max_joint_rows}")
        if min(am_only_scale, lm_only_scale) < 0 or am_only_scale + lm_only_scale > 1:
            raise ValueError(
                f"Invalid smoothing scales: {am_only_scale}, {lm_only_scale}"
            )
        self.am_only_scale = am_only_scale
        self.lm_only_scale = lm_only_scale
        self.prune_range = prune_range
        self.max_joint_rows = max_joint_rows
        self.simple_loss_scale = simple_loss_scale
        self.warmup_steps = warmup_steps
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def build(self, encoder_size: int, decoder_size: int, vocab_size: int) -> None:
        """Create the projections of the simple joiner.

        Args:
            encoder_size: Encoder output size.
            decoder_size: Prediction network output size.
            vocab_size: Vocabulary size, including blank.

        """
        self.encoder_projection = torch.nn.Linear(encoder_size, vocab_size)
        self.decoder_projection = torch.nn.Linear(decoder_size, vocab_size)

    def forward(self, inputs: LossInput) -> torch.Tensor:
        """Compute the scaled sum of the simple and the pruned loss.

        Args:
            inputs: Outputs of the model for one batch.

        Returns:
            A scalar tensor.

        Raises:
            RuntimeError: If the kernels cannot run on the inputs' device.

        """
        frame_lengths, label_lengths = inputs.encoder_out_lens, inputs.target_lens
        decoder_out = inputs.compute_decoder_out()
        positions = decoder_out.size(1)
        self._check_device(decoder_out.device)
        blank, label = self._run_simple_joiner(inputs, decoder_out)

        def compute_log_likelihood(blank, label):
            return self._compute_simple_log_likelihood(
                blank, label, frame_lengths, label_lengths
            )

        simple = compute_log_likelihood(blank, label)

        # The occupancy of an arc is the gradient of the log-likelihood with
        # respect to its log-probability.
        if torch.is_grad_enabled():
            blank_grad, label_grad = torch.autograd.grad(
                simple.sum(), (blank, label), retain_graph=True
            )
        else:
            with torch.enable_grad():
                leaves = (
                    blank.detach().requires_grad_(),
                    label.detach().requires_grad_(),
                )
                blank_grad, label_grad = torch.autograd.grad(
                    compute_log_likelihood(*leaves).sum(), leaves
                )

        # The narrowest band that a path can still follow, k2's rule.
        needed = int(((label_lengths - 1) // frame_lengths).max()) + 2
        size = min(max(self.prune_range, needed), positions)
        size = max(size, min(2, positions))
        starts = choose_band_starts(
            blank_grad, label_grad, frame_lengths, label_lengths, size
        )
        pruned = self._compute_pruned_log_likelihood(inputs, decoder_out, starts, size)

        progress = 1.0
        if self.warmup_steps > 0:
            progress = min(self.steps.item() / self.warmup_steps, 1.0)
            if self.training:
                self.steps += 1
        pruned_scale = 0.1 + 0.9 * progress
        simple_scale = 1.0 - progress * (1.0 - self.simple_loss_scale)
        return -(simple_scale * simple + pruned_scale * pruned).mean()

    def _check_device(self, device):
        """Refuse devices without kernels."""
        require_kernels(device)

    def _compute_simple_log_likelihood(
        self, blank, label, frame_lengths, label_lengths
    ):
        """Run the RNN-T lattice of the simple joiner, (B,)."""
        # Imported here: only computing a loss needs triton.
        from espnet3.systems.transducer.src.kernels.lattice import (
            compute_rnnt_log_likelihood,
        )

        return compute_rnnt_log_likelihood(blank, label, frame_lengths, label_lengths)

    def _run_simple_joiner(self, inputs, decoder_out):
        """Compute blank and label log-probabilities of the simple joiner.

        The encoder projection, (B, T, V), is the largest tensor of this loss.
        It is built for a few frames at a time, normalized by a kernel that
        never forms the sum of the two projections, and built again in the
        backward pass.
        """
        from espnet3.systems.transducer.src.kernels.simple import (
            compute_simple_log_normalizer,
        )

        targets = inputs.targets
        batch, labels = targets.shape
        label_scores = self.decoder_projection(decoder_out).float()
        # The normalizer of each chunk, kept for when checkpoint runs the chunk
        # again to rebuild its graph: (B, t, U + 1) is small.
        known = {}
        smoothed = self.am_only_scale > 0 or self.lm_only_scale > 0
        unigram = None
        if smoothed:
            mean = label_scores.softmax(-1).mean(dim=(0, 1))
            unigram = (mean + torch.finfo(mean.dtype).tiny).log()

        def compute_chunk(index, encoder_out, label_scores, unigram):
            frame_scores = self.encoder_projection(encoder_out).float()
            normalizer = compute_simple_log_normalizer(
                frame_scores, label_scores, known.get(index)
            )
            known[index] = normalizer.detach()
            blank = (
                frame_scores[:, :, None, 0] + label_scores[:, None, :, 0] - normalizer
            )
            label = (
                frame_scores.gather(
                    2, targets[:, None].expand(batch, frame_scores.size(1), labels)
                )
                + label_scores[:, :-1]
                .gather(2, targets[:, :, None])
                .squeeze(2)[:, None]
                - normalizer[:, :, :-1]
            )
            if smoothed:
                blank, label = smooth_simple_log_probs(
                    blank,
                    label,
                    frame_scores,
                    label_scores,
                    unigram,
                    targets,
                    self.am_only_scale,
                    self.lm_only_scale,
                )
            return blank, label

        frames_per_chunk = max(1, self.max_joint_rows // batch)
        outputs = [
            checkpoint(
                compute_chunk,
                index,
                encoder_out,
                label_scores,
                unigram,
                use_reentrant=False,
            )
            for index, encoder_out in enumerate(
                inputs.encoder_out.split(frames_per_chunk, dim=1)
            )
        ]
        return tuple(torch.cat(parts, dim=1) for parts in zip(*outputs))

    def _compute_pruned_log_likelihood(self, inputs, decoder_out, starts, size):
        """Compute the log-likelihood of the joint network on the band, (B,).

        The band is written into a full lattice in which every path that leaves
        it has probability zero, so no banded kernel is needed: blank is
        impossible outside the band and where the next frame's band starts
        later. Label weights outside the band are 0, which only feeds states
        that can no longer advance.
        """
        from espnet3.systems.transducer.src.kernels.lattice import (
            compute_rnnt_log_likelihood,
        )

        frame_lengths, label_lengths = inputs.encoder_out_lens, inputs.target_lens
        batch, frames = starts.shape
        positions = decoder_out.size(1)
        time = torch.arange(frames, device=starts.device)[None, :]
        # Start of the next frame's band; the last frame keeps its own.
        following = torch.cat([starts[:, 1:], starts[:, -1:]], dim=1)
        following = torch.where(time + 1 < frame_lengths[:, None], following, starts)

        index = list_band_positions(
            starts, size, frame_lengths, label_lengths, positions
        )
        utterance_index, frame_index, position_index = index
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[
            utterance_index, position_index
        ]
        blank_values, label_values = compute_joint_log_probs(
            inputs.joint_network,
            inputs.joint_network.lin_enc(inputs.encoder_out),
            inputs.joint_network.lin_dec(decoder_out),
            *index,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
        )
        blank = blank_values.new_full((batch, frames, positions), LOG_ZERO)
        label = blank_values.new_zeros((batch, frames, positions))
        stays = position_index >= following[utterance_index, frame_index]
        blank[utterance_index[stays], frame_index[stays], position_index[stays]] = (
            blank_values[stays]
        )
        label[index] = label_values
        return compute_rnnt_log_likelihood(
            blank, label[:, :, :-1], frame_lengths, label_lengths
        )


class PrunedTDTLoss(PrunedRNNTLoss):
    """Simple joiner loss plus TDT loss of the joint network on a band.

    The band is chosen as in :class:`PrunedRNNTLoss`: the simple joiner
    predicts tokens only and its lattice is the RNN-T one. The joint network,
    which also predicts durations, is evaluated on the band, and the TDT
    lattice runs with every state outside the band made a dead end. No paper
    describes this combination; it is not validated by training.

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
        am_only_scale: See :class:`PrunedRNNTLoss`.
        lm_only_scale: See :class:`PrunedRNNTLoss`.

    Raises:
        ValueError: If an argument is out of range.

    Examples:
        >>> PrunedTDTLoss(durations=[0, 1, 2]).extra_outputs
        3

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
        am_only_scale: float = 0.0,
        lm_only_scale: float = 0.0,
        **legacy,
    ):
        """Validate and store the arguments."""
        super().__init__(
            prune_range,
            simple_loss_scale,
            warmup_steps,
            weight,
            max_joint_rows,
            am_only_scale,
            lm_only_scale,
            **legacy,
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

    def _compute_pruned_log_likelihood(self, inputs, decoder_out, starts, size):
        """Compute the TDT log-likelihood of the joint network on the band."""
        if self.training and self.omega > 0 and torch.rand(()).item() < self.omega:
            return super()._compute_pruned_log_likelihood(
                inputs, decoder_out, starts, size
            )
        # Imported here: only computing a loss needs triton.
        from espnet3.systems.transducer.src.kernels.tdt import (
            compute_tdt_log_likelihood,
        )

        lengths = (inputs.encoder_out_lens, inputs.target_lens)
        batch, frames = starts.shape
        positions = decoder_out.size(1)
        index = list_band_positions(starts, size, *lengths, positions)
        next_label = torch.nn.functional.pad(inputs.targets, (0, 1))[index[0], index[2]]
        blank_values, label_values, duration_values = compute_joint_log_probs(
            inputs.joint_network,
            inputs.joint_network.lin_enc(inputs.encoder_out),
            inputs.joint_network.lin_dec(decoder_out),
            *index,
            next_label,
            inputs.vocab_size,
            self.max_joint_rows,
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
        blank[index] = blank_values
        label[index] = label_values
        duration[index] = duration_values
        return compute_tdt_log_likelihood(
            blank, label[:, :, :-1], duration, self.durations, *lengths
        )
