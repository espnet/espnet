"""Unit tests for espnet3.systems.lace.src.compression.cosine_similarity."""

import torch

from espnet3.systems.lace.src.compression.cosine_similarity import (
    CosineSimilarityCompression,
)


def _build_two_segment_input():
    """Three frames along one axis, then three along an orthogonal axis."""
    first = torch.tensor([1.0, 0.0]).expand(3, 2)
    second = torch.tensor([0.0, 1.0]).expand(3, 2)
    return torch.cat([first, second]).unsqueeze(0)  # (1, 6, 2)


def test_rate_none_returns_per_frame_segmentation():
    """``rate=None`` is the identity segmentation."""
    x = torch.randn(2, 7, 4)
    output = CosineSimilarityCompression()(x, rate=None)
    assert torch.equal(output.reconstructed_features, x)
    assert torch.equal(output.expected_length, torch.full((2, 1), 7.0))


def test_boundary_placed_where_similarity_drops_below_rate():
    """A boundary opens where consecutive frames are dissimilar."""
    x = _build_two_segment_input()
    output = CosineSimilarityCompression(max_tokens_per_group=None)(x, rate=0.5)
    assert output.boundary_soft.tolist() == [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    assert output.segment_idx.tolist() == [[0, 0, 0, 1, 1, 1]]
    assert output.expected_length.tolist() == [[2.0]]
    assert torch.allclose(output.reconstructed_features, x, atol=1e-4)


def test_max_tokens_per_group_splits_long_segments():
    """The cap splits one long natural segment into chunks."""
    x = torch.ones(1, 7, 2)  # one natural segment of 7 identical frames
    output = CosineSimilarityCompression(max_tokens_per_group=3)(x, rate=0.5)
    assert output.segment_idx.tolist() == [[0, 0, 0, 1, 1, 1, 2]]


def test_higher_rate_never_gives_fewer_segments():
    """The segment count is monotone in the threshold."""
    torch.manual_seed(0)
    x = torch.randn(3, 30, 8)
    model = CosineSimilarityCompression(max_tokens_per_group=None)
    low = model(x, rate=0.1).expected_length
    high = model(x, rate=0.9).expected_length
    assert (high >= low).all()


def test_per_sample_rate_tensor_matches_scalar_rates():
    """A (B,) rate tensor equals running each item with its own float rate."""
    torch.manual_seed(0)
    x = torch.randn(2, 20, 8)
    model = CosineSimilarityCompression()
    output = model(x, rate=torch.tensor([0.2, 0.8]))
    for index, rate in enumerate([0.2, 0.8]):
        single = model(x[index : index + 1], rate=rate)
        assert torch.equal(output.segment_idx[index], single.segment_idx[0])


def test_anchor_boundary_restricts_boundaries_to_anchor_set():
    """Anchored layers only cut at anchor positions."""
    torch.manual_seed(0)
    x = torch.randn(2, 20, 8)
    anchor_boundary = torch.zeros(2, 20, dtype=torch.long)
    anchor_boundary[:, [5, 10, 15]] = 1
    model = CosineSimilarityCompression(max_tokens_per_group=None)
    output = model(x, rate=1.0, anchor_boundary=anchor_boundary)
    assert (output.boundary_soft.bool() & ~anchor_boundary.bool()).sum() == 0


def _anchors(length, positions):
    """Return a (1, length) anchor tensor with ones at ``positions``."""
    anchor_boundary = torch.zeros(1, length, dtype=torch.long)
    anchor_boundary[0, positions] = 1
    return anchor_boundary


def test_length_cap_splits_an_anchored_layer_on_an_anchor():
    """A forced split lands on an anchor, not on the frame the cap counts to."""
    x = torch.ones(1, 6, 2)  # one natural segment of 6 identical frames
    model = CosineSimilarityCompression(max_tokens_per_group=4)
    output = model(x, rate=0.5, anchor_boundary=_anchors(6, [3]))
    assert output.boundary_soft.tolist() == [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    assert output.segment_idx.tolist() == [[0, 0, 0, 1, 1, 1]]


def test_length_cap_takes_the_latest_anchor_within_reach():
    """Segments stay as long as the cap allows when several anchors fit."""
    x = torch.ones(1, 10, 2)
    model = CosineSimilarityCompression(max_tokens_per_group=4)
    output = model(x, rate=0.5, anchor_boundary=_anchors(10, [1, 2, 3, 5, 7, 8]))
    # 0 -> 3 (latest of 1, 2, 3), 3 -> 7 (latest of 5, 7), then 3 frames remain.
    assert output.boundary_soft[0].nonzero().flatten().tolist() == [3, 7]


def test_length_cap_never_leaves_the_anchor_set():
    """With the cap on, every boundary of an anchored layer is an anchor."""
    generator = torch.Generator().manual_seed(0)
    for cap in (1, 2, 4):
        model = CosineSimilarityCompression(max_tokens_per_group=cap)
        for rate in (0.0, 0.5, 1.0):
            x = torch.randn(4, 30, 8, generator=generator)
            anchor_boundary = (torch.rand(4, 30, generator=generator) < 0.3).long()
            output = model(x, rate=rate, anchor_boundary=anchor_boundary)
            outside = output.boundary_soft.bool() & ~anchor_boundary.bool()
            assert outside.sum() == 0, (cap, rate)


def test_anchored_segment_exceeds_the_cap_only_where_no_anchor_is_within_reach():
    """The cap holds wherever the anchor set lets it hold."""
    generator = torch.Generator().manual_seed(1)
    cap = 3
    model = CosineSimilarityCompression(max_tokens_per_group=cap)
    x = torch.ones(6, 40, 4)  # no similarity boundary, so the cap does all cuts
    anchor_boundary = (torch.rand(6, 40, generator=generator) < 0.35).long()
    output = model(x, rate=0.5, anchor_boundary=anchor_boundary)
    over_long = 0
    for boundary, anchors in zip(output.boundary_soft.bool(), anchor_boundary.bool()):
        starts = [0] + boundary.nonzero().flatten().tolist() + [40]
        for start, end in zip(starts[:-1], starts[1:]):
            if end - start > cap:
                over_long += 1
                assert not anchors[start + 1 : start + cap + 1].any(), (start, end)
    assert over_long > 0


def test_segment_exceeds_the_cap_when_no_anchor_is_within_reach():
    """Anchors win over the cap, and the split waits for the next anchor."""
    x = torch.ones(1, 8, 2)
    model = CosineSimilarityCompression(max_tokens_per_group=2)
    output = model(x, rate=0.5, anchor_boundary=_anchors(8, [5]))
    assert output.boundary_soft[0].nonzero().flatten().tolist() == [5]
    without_anchors = model(x, rate=0.5, anchor_boundary=_anchors(8, []))
    assert without_anchors.boundary_soft.sum() == 0


def test_length_cap_with_every_frame_an_anchor_matches_the_unanchored_cap():
    """Anchoring on all frames restricts nothing, so the cap acts as usual."""
    torch.manual_seed(0)
    x = torch.randn(3, 25, 8)
    model = CosineSimilarityCompression(max_tokens_per_group=3)
    every_frame = torch.ones(3, 25, dtype=torch.long)
    for rate in (0.0, 0.3, 1.0):
        anchored = model(x, rate=rate, anchor_boundary=every_frame)
        plain = model(x, rate=rate)
        assert torch.equal(anchored.boundary_soft, plain.boundary_soft), rate


def test_length_cap_keeps_the_similarity_boundaries_of_an_anchored_layer():
    """Forced splits are added to the thresholded boundaries, never replace them."""
    torch.manual_seed(0)
    x = torch.randn(2, 30, 8)
    anchor_boundary = (torch.rand(2, 30) < 0.4).long()
    uncapped = CosineSimilarityCompression(max_tokens_per_group=None)
    capped = CosineSimilarityCompression(max_tokens_per_group=3)
    natural = uncapped(x, rate=0.2, anchor_boundary=anchor_boundary).boundary_soft
    with_cap = capped(x, rate=0.2, anchor_boundary=anchor_boundary).boundary_soft
    assert (natural.bool() & ~with_cap.bool()).sum() == 0
    assert with_cap.sum() > natural.sum()


def test_anchored_length_cap_ignores_padding():
    """Padded frames neither count toward a segment nor serve as anchors."""
    x = torch.ones(1, 10, 2)
    padding_mask = torch.zeros(1, 10, dtype=torch.bool)
    padding_mask[0, 4:] = True  # 4 valid frames, which fit the cap of 4
    model = CosineSimilarityCompression(max_tokens_per_group=4)
    output = model(
        x,
        rate=0.5,
        padding_mask=padding_mask,
        anchor_boundary=_anchors(10, [2, 6, 8]),
    )
    assert output.boundary_soft.sum() == 0


def test_padding_positions_never_carry_boundaries():
    """Boundaries are cleared on padded frames."""
    torch.manual_seed(0)
    x = torch.randn(1, 10, 4)
    padding_mask = torch.zeros(1, 10, dtype=torch.bool)
    padding_mask[0, 6:] = True
    output = CosineSimilarityCompression()(x, rate=1.0, padding_mask=padding_mask)
    assert output.boundary_soft[0, 6:].eq(0).all()
