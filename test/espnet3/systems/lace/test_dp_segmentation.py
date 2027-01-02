"""Unit tests for espnet3.systems.lace.src.compression.dp_segmentation."""

import pytest
import torch

from espnet3.systems.lace.src.compression.dp_segmentation import (
    DPSegmentationCompression,
)


def test_rate_none_returns_per_frame_segmentation():
    """``rate=None`` is the identity segmentation."""
    x = torch.randn(2, 7, 4)
    output = DPSegmentationCompression()(x, rate=None)
    assert torch.equal(output.reconstructed_features, x)


@pytest.mark.parametrize("rate, num_segments", [(0.5, 25), (1.0, 50), (0.25, 13)])
def test_segment_count_follows_rate(rate, num_segments):
    """The DP targets exactly ``floor(rate * (T - 1)) + 1`` segments."""
    torch.manual_seed(0)
    x = torch.randn(2, 50, 8)
    output = DPSegmentationCompression(max_span=4)(x, rate=rate)
    assert output.expected_length.tolist() == [[num_segments]] * 2


def test_max_span_raises_segment_count_to_stay_feasible():
    """Too few segments for ``max_span`` are raised to the feasible minimum."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 4)
    output = DPSegmentationCompression(max_span=2)(x, rate=0.1)
    assert output.expected_length.item() == 6.0
    assert torch.bincount(output.segment_idx[0]).max() <= 2


def test_dp_finds_the_minimum_distortion_split():
    """Two constant halves are split exactly at their junction."""
    values = [0.0, 0.0, 0.0, 5.0, 5.0, 5.0]
    x = torch.tensor(values).view(1, 6, 1)
    # rate * (T - 1) = 0.3 * 5 -> k = 1 -> 2 segments
    output = DPSegmentationCompression(max_span=None)(x, rate=0.3)
    assert output.segment_idx.tolist() == [[0, 0, 0, 1, 1, 1]]
    assert torch.allclose(output.reconstructed_features, x, atol=1e-4)


def test_anchor_boundary_restricts_boundaries_to_anchor_set():
    """Anchored DP only cuts at anchor positions."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 4)
    anchor_boundary = torch.zeros(1, 12, dtype=torch.long)
    anchor_boundary[0, [3, 6, 9]] = 1
    output = DPSegmentationCompression(max_span=4)(
        x, rate=0.3, anchor_boundary=anchor_boundary
    )
    assert (output.boundary_soft.bool() & ~anchor_boundary.bool()).sum() == 0
    assert output.expected_length.item() == 4.0


def _anchors(length, positions):
    """Return a (1, length) anchor tensor with ones at ``positions``."""
    anchor_boundary = torch.zeros(1, length, dtype=torch.long)
    anchor_boundary[0, positions] = 1
    return anchor_boundary


def _cuts(output):
    """Return the boundary positions of a single-sequence output."""
    return output.boundary_soft[0].nonzero().flatten().tolist()


def _distortion(x, cuts):
    """Return the summed L2 distance of the frames of ``x`` to their segment mean."""
    edges = [0] + list(cuts) + [x.shape[0]]
    total = 0.0
    for start, end in zip(edges[:-1], edges[1:]):
        frames = x[start:end]
        total += (frames - frames.mean(dim=0, keepdim=True)).norm(dim=-1).sum().item()
    return total


def _anchored_partitions(length, anchors, max_span):
    """Yield every cut set an anchored layer may produce.

    The cuts are a subset of ``anchors``, and a segment is longer than
    ``max_span`` only when no anchor lies inside it.
    """
    for mask in range(2 ** len(anchors)):
        cuts = [a for index, a in enumerate(anchors) if mask >> index & 1]
        edges = [0] + cuts + [length]
        allowed = True
        for start, end in zip(edges[:-1], edges[1:]):
            inside = any(start < a < end for a in anchors)
            if max_span is not None and end - start > max_span and inside:
                allowed = False
        if allowed:
            yield cuts


def test_anchored_target_below_reach_takes_the_fewest_anchored_segments():
    """A target the anchors cannot give is raised, and the cuts stay on anchors."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 4)
    # rate 0.2 asks for 3 segments, and 3 anchored segments break max_span.
    output = DPSegmentationCompression(max_span=4)(
        x, rate=0.2, anchor_boundary=_anchors(12, [3, 6, 9])
    )
    assert _cuts(output) == [3, 6, 9]


def test_anchored_target_above_reach_cuts_at_every_anchor():
    """A layer cannot have more segments than its anchors allow."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 4)
    output = DPSegmentationCompression(max_span=4)(
        x, rate=1.0, anchor_boundary=_anchors(12, [2, 5, 7])
    )
    assert _cuts(output) == [2, 5, 7]


def test_layer_without_any_anchor_makes_no_cut():
    """An empty anchor set leaves one segment, whatever the rate and the span."""
    torch.manual_seed(0)
    x = torch.randn(1, 10, 4)
    output = DPSegmentationCompression(max_span=4)(
        x, rate=0.5, anchor_boundary=torch.zeros(1, 10)
    )
    assert _cuts(output) == []
    assert output.expected_length.item() == 1.0
    assert torch.allclose(
        output.reconstructed_features, x.mean(dim=1, keepdim=True).expand_as(x)
    )


def test_segment_exceeds_max_span_only_across_a_gap_without_anchors():
    """Anchors win over ``max_span`` where they are too far apart."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 4)
    # The only anchor leaves two 6-frame segments, longer than max_span=4.
    output = DPSegmentationCompression(max_span=4)(
        x, rate=0.3, anchor_boundary=_anchors(12, [6])
    )
    assert _cuts(output) == [6]


@pytest.mark.parametrize("max_span", [2, 4, None])
def test_anchored_dp_gives_the_best_allowed_anchored_partition(max_span):
    """The anchored DP matches an exhaustive search over the allowed cut sets."""
    generator = torch.Generator().manual_seed(0)
    model = DPSegmentationCompression(max_span=max_span)
    length = 14
    raised = 0
    for _ in range(12):
        x = torch.randn(1, length, 3, generator=generator)
        count = int(torch.randint(0, 7, (1,), generator=generator))
        chosen = torch.randperm(length - 1, generator=generator)[:count] + 1
        anchors = sorted(chosen.tolist())
        for rate in (0.1, 0.4, 0.7, 1.0):
            output = model(x, rate=rate, anchor_boundary=_anchors(length, anchors))
            cuts = _cuts(output)
            assert set(cuts) <= set(anchors)

            target = int(rate * (length - 1)) + 1
            if max_span is not None:
                target = max(target, -(-length // max_span))
            allowed = list(_anchored_partitions(length, anchors, max_span))
            counts = sorted({len(partition) + 1 for partition in allowed})
            reachable = [c for c in counts if c >= target]
            expected_count = reachable[0] if reachable else counts[-1]
            assert len(cuts) + 1 == expected_count
            raised += expected_count != target

            best = min(
                _distortion(x[0], partition)
                for partition in allowed
                if len(partition) + 1 == expected_count
            )
            assert _distortion(x[0], cuts) == pytest.approx(best, rel=1e-5)
    assert raised > 0


def test_anchored_dp_ignores_anchors_on_padding():
    """An anchor on a padded frame is not a place to cut."""
    torch.manual_seed(0)
    x = torch.randn(1, 12, 4)
    padding_mask = torch.zeros(1, 12, dtype=torch.bool)
    padding_mask[0, 8:] = True
    output = DPSegmentationCompression(max_span=4)(
        x,
        rate=1.0,
        padding_mask=padding_mask,
        anchor_boundary=_anchors(12, [4, 9, 10]),
    )
    assert _cuts(output) == [4]


def test_padding_and_per_sample_rates():
    """Padding carries no boundary and a one-frame sequence is one segment."""
    torch.manual_seed(0)
    x = torch.randn(2, 10, 4)
    padding_mask = torch.zeros(2, 10, dtype=torch.bool)
    padding_mask[0, 6:] = True
    padding_mask[1, 1:] = True  # a single valid frame
    output = DPSegmentationCompression()(
        x, rate=torch.tensor([0.5, 0.5]), padding_mask=padding_mask
    )
    assert output.boundary_soft[0, 6:].eq(0).all()
    assert output.expected_length[1].item() == 1.0


def test_uniform_segment_fallback_covers_all_segments():
    """The uniform fallback spreads the frames over every segment."""
    segment_idx = DPSegmentationCompression._segment_uniformly(7, 3, "cpu")
    assert segment_idx.tolist() == [0, 0, 0, 1, 1, 2, 2]


def test_gradient_flows_through_segment_average():
    """The hard DP boundaries still let gradients reach the input."""
    x = torch.randn(1, 8, 4, requires_grad=True)
    output = DPSegmentationCompression()(x, rate=0.5)
    output.reconstructed_features.sum().backward()
    assert x.grad is not None
