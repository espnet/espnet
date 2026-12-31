import pytest
import torch

from espnet2.legacy.nets.pytorch_backend.nets_utils import pad_list
from espnet2.legacy.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos


def _reference_add_sos_eos(ys_pad, sos, eos, ignore_id, repeat=1):
    _sos = ys_pad.new([sos]).tile(repeat)
    _eos = ys_pad.new([eos]).tile(repeat)
    ys = [y[y != ignore_id] for y in ys_pad]
    ys_in = [torch.cat([_sos, y], dim=0) for y in ys]
    ys_out = [torch.cat([y, _eos], dim=0) for y in ys]
    return pad_list(ys_in, eos), pad_list(ys_out, ignore_id)


def _assert_matches_reference(ys_pad, sos, eos, ignore_id, repeat=1):
    ys_orig = ys_pad.clone()
    ref_in, ref_out = _reference_add_sos_eos(ys_pad, sos, eos, ignore_id, repeat=repeat)
    got_in, got_out = add_sos_eos(ys_pad, sos, eos, ignore_id, repeat=repeat)

    assert torch.equal(ys_pad, ys_orig)
    assert got_in.shape == ref_in.shape
    assert got_out.shape == ref_out.shape
    assert got_in.dtype == ref_in.dtype == ys_pad.dtype
    assert got_out.dtype == ref_out.dtype == ys_pad.dtype
    assert got_in.device == ref_in.device == ys_pad.device
    assert got_out.device == ref_out.device == ys_pad.device
    assert got_in.is_contiguous()
    assert got_out.is_contiguous()
    assert torch.equal(got_in, ref_in)
    assert torch.equal(got_out, ref_out)


@pytest.mark.parametrize("repeat", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "rows, sos, eos, ignore_id",
    [
        # Trailing padding columns beyond the longest valid sequence.
        ([[1, 2, 3, -1, -1], [4, -1, -1, -1, -1]], 10, 11, -1),
        # Ignored labels at the start, middle, consecutive positions, and end.
        ([[-1, 1, -1, -1, 2, 3, -1], [4, -1, 5, -1, -1, -1, -1]], 10, 11, -1),
        # Empty transcript mixed with non-empty transcripts.
        ([[1, 2, -1, -1], [-1, -1, -1, -1], [3, -1, 4, -1]], 10, 11, -1),
        # All transcripts empty.
        ([[-1, -1, -1], [-1, -1, -1]], 10, 11, -1),
        # Zero-length sequence dimension.
        ([[], []], 10, 11, -1),
        # Single row with varying padding.
        ([[7, -1, 8, 9, -1, -1]], 10, 11, -1),
        # No ignore_id anywhere in the batch.
        ([[1, 2, 3], [4, 5, 6]], 10, 11, -1),
        # Custom and negative ignore_id values.
        ([[1, -100, 2, -100], [-100, 3, 4, 5]], 0, 2, -100),
        ([[1, 99, 2, 99], [99, 99, 99, 99]], 5, 6, 99),
        ([[1, 0, 2, 0], [3, 0, 0, 0]], 4, 5, 0),
        # Matching sos / eos / ignore_id values.
        ([[1, 2, -1], [3, -1, -1]], 9, 9, -1),
        ([[1, 2, 9], [9, 3, 9]], 9, 8, 9),
        ([[1, 2, 9], [9, 3, 9]], 8, 9, 9),
        ([[1, 2, 9], [9, 9, 9]], 9, 9, 9),
    ],
)
def test_add_sos_eos_matches_reference(rows, sos, eos, ignore_id, repeat):
    ys_pad = torch.tensor(rows, dtype=torch.long)
    _assert_matches_reference(ys_pad, sos, eos, ignore_id, repeat=repeat)


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.float32])
def test_add_sos_eos_dtypes_and_non_contiguous(dtype):
    ys_pad = torch.tensor([[1, -1, 3], [2, 4, -1]], dtype=dtype)
    _assert_matches_reference(ys_pad, 8, 9, -1, repeat=2)
    non_contig = ys_pad.t()
    assert not non_contig.is_contiguous()
    _assert_matches_reference(non_contig, 8, 9, -1, repeat=2)


def test_add_sos_eos_accepts_scalar_tensors():
    ys_pad = torch.tensor([[1, -1, 2], [-1, -1, -1]], dtype=torch.long)
    _assert_matches_reference(ys_pad, torch.tensor(10), torch.tensor(11), -1, repeat=2)


def test_add_sos_eos_randomized():
    g = torch.Generator().manual_seed(0)
    for _ in range(40):
        batch = int(torch.randint(1, 9, (1,), generator=g))
        maxlen = int(torch.randint(0, 12, (1,), generator=g))
        ignore_id = int(torch.randint(-3, 2, (1,), generator=g))
        sos = int(torch.randint(0, 6, (1,), generator=g))
        eos = int(torch.randint(0, 6, (1,), generator=g))
        repeat = int(torch.randint(1, 4, (1,), generator=g))
        ys_pad = torch.randint(0, 6, (batch, maxlen), generator=g)
        drop = torch.rand((batch, maxlen), generator=g) < 0.35
        ys_pad = ys_pad.masked_fill(drop, ignore_id)
        _assert_matches_reference(ys_pad, sos, eos, ignore_id, repeat=repeat)


def test_add_sos_eos_avoids_nonzero_and_reads_host_once(monkeypatch):
    ys_pad = torch.randint(0, 20, (64, 15))
    ys_pad[:, 10:] = -1
    ys_pad[5, :] = -1
    ys_pad[12, 3] = -1
    ref_in, ref_out = _reference_add_sos_eos(ys_pad, 20, 21, -1, repeat=2)

    orig_item = torch.Tensor.item
    item_calls = []

    def fail_nonzero(self, *args, **kwargs):
        raise AssertionError("add_sos_eos should not call nonzero()")

    def fail_tolist(self, *args, **kwargs):
        raise AssertionError("add_sos_eos should not call tolist()")

    def count_item(self):
        item_calls.append(self.shape)
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "nonzero", fail_nonzero)
    monkeypatch.setattr(torch.Tensor, "tolist", fail_tolist)
    monkeypatch.setattr(torch.Tensor, "item", count_item)
    got_in, got_out = add_sos_eos(ys_pad, 20, 21, -1, repeat=2)
    monkeypatch.undo()

    assert len(item_calls) == 1
    assert torch.equal(got_in, ref_in)
    assert torch.equal(got_out, ref_out)
