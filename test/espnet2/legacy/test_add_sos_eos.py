import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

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


class _SyncOpCounter(TorchDispatchMode):
    """Record the operators that make the CPU wait for the GPU.

    Boolean-mask indexing reaches the dispatcher as ``index`` and never calls
    ``Tensor.nonzero``, so the operators are counted here instead of patching
    the Tensor methods.
    """

    SYNC_OPS = ("index", "nonzero", "masked_select", "_local_scalar_dense")

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if name in self.SYNC_OPS:
            self.calls.append(name)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("batch_size", [4, 64])
def test_add_sos_eos_reads_host_once(batch_size):
    ys_pad = torch.randint(0, 20, (batch_size, 15))
    ys_pad[:, 10:] = -1
    ys_pad[1, :] = -1
    ys_pad[2, 3] = -1

    # The row-by-row reference waits once per row, so the counter sees the loop.
    with _SyncOpCounter() as counter:
        ref_in, ref_out = _reference_add_sos_eos(ys_pad, 20, 21, -1, repeat=2)
    assert counter.calls == ["index"] * batch_size

    # One read of the longest length, for any batch size.
    with _SyncOpCounter() as counter:
        got_in, got_out = add_sos_eos(ys_pad, 20, 21, -1, repeat=2)
    assert counter.calls == ["_local_scalar_dense"]
    assert torch.equal(got_in, ref_in)
    assert torch.equal(got_out, ref_out)
