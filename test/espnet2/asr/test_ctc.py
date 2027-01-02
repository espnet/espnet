import pytest
import torch

from espnet2.asr.ctc import CTC


@pytest.fixture
def ctc_args():
    bs = 2
    h = torch.randn(bs, 10, 10)
    h_lens = torch.LongTensor([10, 8])
    y = torch.randint(0, 4, [2, 5])
    y_lens = torch.LongTensor([5, 2])
    return h, h_lens, y, y_lens


@pytest.mark.parametrize("ctc_type", ["builtin"])
def test_ctc_forward_backward(ctc_type, ctc_args):
    ctc = CTC(encoder_output_size=10, odim=5, ctc_type=ctc_type)
    ctc(*ctc_args).sum().backward()


def test_ctc_dropout_only_in_training(ctc_args):
    ctc = CTC(encoder_output_size=10, odim=5, dropout_rate=0.5)
    without_dropout = CTC(encoder_output_size=10, odim=5, dropout_rate=0.0)
    without_dropout.load_state_dict(ctc.state_dict())

    assert ctc(*ctc_args) != without_dropout(*ctc_args)
    ctc.eval()
    assert ctc(*ctc_args) == without_dropout(*ctc_args)


@pytest.mark.parametrize("ctc_type", ["builtin"])
def test_ctc_softmax(ctc_type, ctc_args):
    ctc = CTC(encoder_output_size=10, odim=5, ctc_type=ctc_type)
    ctc.softmax(ctc_args[0])


@pytest.mark.parametrize("ctc_type", ["builtin"])
def test_ctc_log_softmax(ctc_type, ctc_args):
    ctc = CTC(encoder_output_size=10, odim=5, ctc_type=ctc_type)
    ctc.log_softmax(ctc_args[0])


@pytest.mark.parametrize("ctc_type", ["builtin"])
def test_ctc_argmax(ctc_type, ctc_args):
    ctc = CTC(encoder_output_size=10, odim=5, ctc_type=ctc_type)
    ctc.argmax(ctc_args[0])


def test_bayes_risk_ctc(ctc_args):
    # Skip the test if K2 is not installed
    try:
        import k2  # noqa
    except ImportError:
        return

    builtin_ctc = CTC(encoder_output_size=10, odim=5, ctc_type="builtin")
    bayes_risk_ctc = CTC(encoder_output_size=10, odim=5, ctc_type="brctc")
    bayes_risk_ctc.ctc_lo = builtin_ctc.ctc_lo

    builtin_ctc_loss = builtin_ctc(*ctc_args)
    bayes_risk_ctc_loss = bayes_risk_ctc(*ctc_args)

    assert torch.abs(builtin_ctc_loss - bayes_risk_ctc_loss) < 1e-6


def test_ctc_forced_align(ctc_args):
    _ = pytest.importorskip("torchaudio")

    ctc = CTC(encoder_output_size=10, odim=5, ctc_type="builtin")
    hs_pad, hlens, ys_pad, ys_lens = ctc_args
    # Forced alignment only works with batch size 1.
    hs_pad = hs_pad[0:1, :]
    hlens = hlens[0:1]
    ys_pad = ys_pad[0:1, :]
    ys_lens = ys_lens[0:1]
    b, t, _ = hs_pad.shape
    blank_idx = 0
    ys_pad[ys_pad == blank_idx] = (
        1  # make sure there is no blank in the target sequence
    )
    aligns, scores = ctc.forced_align(
        hs_pad=hs_pad, hlens=hlens, ys_pad=ys_pad, ys_lens=ys_lens, blank_idx=blank_idx
    )
    assert aligns.shape == (b, t)
    assert scores.shape == (b, t)


def test_ctc_rejects_removed_gtnctc():
    with pytest.raises(ValueError, match='"gtnctc" was removed'):
        CTC(encoder_output_size=10, odim=5, ctc_type="gtnctc")


def test_ctc_rejects_unknown_type():
    with pytest.raises(ValueError, match="ctc_type must be"):
        CTC(encoder_output_size=10, odim=5, ctc_type="unknown")


@pytest.mark.parametrize(
    "rows, lens",
    [
        # Trailing padding containing non-zero tokens past each length.
        ([[1, 2, 3, 9, 9], [4, 5, 8, 8, 8]], [3, 2]),
        # Empty target mixed with non-empty targets.
        ([[1, 2, 9, 9], [7, 7, 7, 7], [3, 4, 5, 9]], [2, 0, 3]),
        # All targets empty.
        ([[7, 8], [9, 6]], [0, 0]),
        # Single row.
        ([[1, 2, 3, 4]], [4]),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_ctc_forward_targets_match_row_slicing(rows, lens, dtype, monkeypatch):
    ys_pad = torch.tensor(rows, dtype=dtype)
    ys_lens = torch.tensor(lens, dtype=torch.long)
    expected = torch.cat([ys_pad[i, :l] for i, l in enumerate(ys_lens)])

    bs, tmax = ys_pad.size(0), 10
    hs_pad = torch.randn(bs, tmax, 10)
    hlens = torch.full((bs,), tmax, dtype=torch.long)
    ctc = CTC(encoder_output_size=10, odim=10, ctc_type="builtin")

    captured = {}
    orig_loss_fn = ctc.loss_fn

    def capture_loss_fn(th_pred, th_target, th_ilen, th_olen):
        captured["th_target"] = th_target
        return orig_loss_fn(th_pred, th_target, th_ilen, th_olen)

    monkeypatch.setattr(ctc, "loss_fn", capture_loss_fn)
    ctc(hs_pad, hlens, ys_pad, ys_lens)
    monkeypatch.undo()

    got = captured["th_target"]
    assert got.dtype == expected.dtype == ys_pad.dtype
    assert got.device == expected.device == ys_pad.device
    assert got.is_contiguous()
    assert torch.equal(got, expected)


def test_ctc_forward_clamps_lengths_like_row_slicing(monkeypatch):
    ys_pad = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
    ys_lens = torch.tensor([5, 2], dtype=torch.long)
    expected = torch.cat([ys_pad[i, :l] for i, l in enumerate(ys_lens)])

    hs_pad = torch.randn(2, 10, 10)
    hlens = torch.tensor([10, 10], dtype=torch.long)
    ctc = CTC(encoder_output_size=10, odim=10, ctc_type="builtin")

    captured = {}

    def capture_loss_fn(th_pred, th_target, th_ilen, th_olen):
        captured["th_target"] = th_target
        return th_pred.new_zeros(())

    monkeypatch.setattr(ctc, "loss_fn", capture_loss_fn)
    ctc(hs_pad, hlens, ys_pad, ys_lens)
    monkeypatch.undo()

    assert torch.equal(captured["th_target"], expected)


def test_ctc_forward_non_contiguous_ys_pad_and_int32_lens(monkeypatch):
    ys_pad = torch.tensor([[1, 4, 7], [2, 5, 8], [3, 6, 9]], dtype=torch.long).t()
    assert not ys_pad.is_contiguous()
    ys_lens = torch.tensor([2, 0, 3], dtype=torch.int32)
    expected = torch.cat([ys_pad[i, :l] for i, l in enumerate(ys_lens)])

    hs_pad = torch.randn(3, 10, 10)
    hlens = torch.tensor([10, 10, 10], dtype=torch.long)
    ctc = CTC(encoder_output_size=10, odim=10, ctc_type="builtin")

    captured = {}
    orig_loss_fn = ctc.loss_fn

    def capture_loss_fn(th_pred, th_target, th_ilen, th_olen):
        captured["th_target"] = th_target
        return orig_loss_fn(th_pred, th_target, th_ilen, th_olen)

    monkeypatch.setattr(ctc, "loss_fn", capture_loss_fn)
    ctc(hs_pad, hlens, ys_pad, ys_lens)
    monkeypatch.undo()

    got = captured["th_target"]
    assert got.is_contiguous()
    assert torch.equal(got, expected)


def test_ctc_forward_does_not_read_ys_lens_per_row(monkeypatch):
    ys_pad = torch.tensor([[1, 2, 3, 9], [4, 5, 9, 9], [6, 9, 9, 9]], dtype=torch.long)
    ys_lens = torch.tensor([3, 2, 1], dtype=torch.long)
    expected = torch.cat([ys_pad[i, :l] for i, l in enumerate(ys_lens)])
    hs_pad = torch.randn(3, 10, 10)
    hlens = torch.tensor([10, 9, 8], dtype=torch.long)
    ctc = CTC(encoder_output_size=10, odim=10, ctc_type="builtin")

    captured = {}
    orig_loss_fn = ctc.loss_fn

    def capture_loss_fn(th_pred, th_target, th_ilen, th_olen):
        captured["th_target"] = th_target
        return orig_loss_fn(th_pred, th_target, th_ilen, th_olen)

    orig_iter = torch.Tensor.__iter__
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    def guard_iter(self):
        if self is ys_lens:
            raise AssertionError("ys_lens was iterated per row")
        return orig_iter(self)

    def guard_tolist(self):
        if self is ys_lens:
            raise AssertionError("ys_lens was copied to the CPU via tolist()")
        return orig_tolist(self)

    def guard_item(self):
        if self is ys_lens:
            raise AssertionError("ys_lens was copied to the CPU via item()")
        return orig_item(self)

    monkeypatch.setattr(ctc, "loss_fn", capture_loss_fn)
    monkeypatch.setattr(torch.Tensor, "__iter__", guard_iter)
    monkeypatch.setattr(torch.Tensor, "tolist", guard_tolist)
    monkeypatch.setattr(torch.Tensor, "item", guard_item)
    ctc(hs_pad, hlens, ys_pad, ys_lens)
    monkeypatch.undo()

    assert torch.equal(captured["th_target"], expected)
