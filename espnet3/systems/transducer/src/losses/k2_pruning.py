# Copyright 2021 Xiaomi Corp. (author: Daniel Povey, Wei Kang)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Band selection and simple-loss smoothing of k2's pruned RNN-T.

Ported from ``k2/python/k2/rnnt_loss.py`` of https://github.com/k2-fsa/k2
(commit 1e5678ee158044affeef522c8416e6bb5a2a3c12), the loss of Kuang et al.,
2022 (arXiv:2206.13236). Modified here: tensors are laid out as (B, T, U + 1),
lengths replace k2's ``boundary``, only regular RNN-T paths are handled, and the
occupancies and lattices come from the kernels of this system instead of k2's
``mutual_information_recursion``.

Shapes: ``B`` utterances, ``T`` encoder frames, ``U`` labels, ``V`` the
vocabulary including blank.
"""

import torch


def bound_monotonically(starts: torch.Tensor) -> torch.Tensor:
    """Lower every value to the smallest one at or after it (k2's lower bound).

    Args:
        starts: (B, T)

    Returns:
        The largest non-decreasing tensor at most ``starts``. (B, T)

    Examples:
        >>> bound_monotonically(torch.tensor([[0, 2, 1, 3]])).tolist()
        [[0, 1, 1, 3]]

    """
    return starts.flip(-1).cummin(-1).values.flip(-1)


def limit_band_starts(starts: torch.Tensor, size: int) -> torch.Tensor:
    """Make band starts begin at 0, never decrease and grow by less than ``size``.

    Args:
        starts: Wished first label position of the band on each frame. (B, T)
        size: Width of the band.

    Returns:
        Adjusted starts. (B, T)

    Examples:
        >>> limit_band_starts(torch.tensor([[0, 0, 4]]), size=3).tolist()
        [[0, 2, 4]]

    """
    offset = (size - 1) * torch.arange(starts.size(1), device=starts.device)
    starts = bound_monotonically(starts)
    # In -(starts - offset), "grows by less than size" reads "never decreases".
    return offset - bound_monotonically(offset - starts).clamp(min=0)


def choose_band_starts(
    blank_occupancy: torch.Tensor,
    label_occupancy: torch.Tensor,
    frame_lengths: torch.Tensor,
    label_lengths: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Choose the first label position of the band on every frame.

    This is k2's ``get_rnnt_prune_ranges``. Each frame takes the band with the
    most blank occupancy, less the occupancy of the label arc that enters the
    band from below. The last frame and the padding end the band at ``U``.

    Args:
        blank_occupancy: Posterior of the blank arc of each state, the gradient
            of the simple log-likelihood with respect to blank. (B, T, U + 1)
        label_occupancy: The same for the label arcs. (B, T, U)
        frame_lengths: Number of frames of each utterance. (B,)
        label_lengths: Number of labels of each utterance. (B,)
        size: Width of the band, at most ``U + 1`` of the padded batch.

    Returns:
        Start of the band. (B, T)

    Examples:
        >>> blank = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        >>> choose_band_starts(
        ...     blank, torch.zeros(1, 2, 2), torch.tensor([2]), torch.tensor([2]), 2
        ... ).tolist()
        [[0, 1]]

    """
    mass = torch.nn.functional.pad(blank_occupancy, (1, 0)).cumsum(-1)
    band_mass = mass[..., size:] - mass[..., :-size]
    entering = torch.nn.functional.pad(label_occupancy, (1, 0))
    best = (band_mass - entering[..., : band_mass.size(-1)]).argmax(-1)

    frame = torch.arange(best.size(1), device=best.device)
    final = (label_lengths - size + 1).clamp(min=0)
    best = torch.where(frame < frame_lengths[:, None] - 1, best, final[:, None])
    return limit_band_starts(best, size)


def smooth_simple_log_probs(
    blank: torch.Tensor,
    label: torch.Tensor,
    frame_scores: torch.Tensor,
    label_scores: torch.Tensor,
    unigram: torch.Tensor,
    targets: torch.Tensor,
    am_only_scale: float,
    lm_only_scale: float,
):
    """Mix in the label-only and frame-only simple joiners, as k2 does.

    Args:
        blank: Blank log-probability of the sum of both scores. (B, T, U + 1)
        label: Next-label log-probability of the sum. (B, T, U)
        frame_scores: Scores of the encoder projection. (B, T, V)
        label_scores: Scores of the decoder projection. (B, U + 1, V)
        unigram: Log of the mean label distribution of the batch, which stands
            in for the decoder in the frame-only joiner. (V,)
        targets: Labels. (B, U)
        am_only_scale: Weight of the frame-only joiner.
        lm_only_scale: Weight of the label-only joiner.

    Returns:
        ``blank`` and ``label``, mixed with those weights.

    Examples:
        >>> blank, label = torch.zeros(1, 1, 1), torch.zeros(1, 1, 0)
        >>> scores, targets = torch.zeros(1, 1, 2), torch.zeros(1, 0).long()
        >>> mixed, _ = smooth_simple_log_probs(
        ...     blank, label, scores, scores, scores[0, 0] - 0.5, targets, 0.0, 0.5
        ... )
        >>> round(mixed.item(), 3)
        -0.347

    """
    batch, frames = frame_scores.shape[:2]
    labels = targets.size(1)
    label_only = label_scores.log_softmax(-1)
    frame_only = (frame_scores + unigram).log_softmax(-1)
    combined_scale = 1.0 - am_only_scale - lm_only_scale
    blank = (
        combined_scale * blank
        + lm_only_scale * label_only[:, None, :, 0]
        + am_only_scale * frame_only[:, :, None, 0]
    )
    label = (
        combined_scale * label
        + lm_only_scale
        * label_only[:, :-1].gather(2, targets[:, :, None]).squeeze(2)[:, None]
        + am_only_scale
        * frame_only.gather(2, targets[:, None].expand(batch, frames, labels))
    )
    return blank, label
