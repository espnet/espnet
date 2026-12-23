import pytest
import torch

from espnet2.layers.mask_along_axis import MaskAlongAxis, MaskAlongAxisVariableMaxWidth


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("replace_with_zero", [False, True])
@pytest.mark.parametrize("dim", ["freq", "time"])
def test_MaskAlongAxis(dim, replace_with_zero, requires_grad):
    freq_mask = MaskAlongAxis(
        dim=dim,
        mask_width_range=30,
        num_mask=2,
        replace_with_zero=replace_with_zero,
    )
    x = torch.randn(2, 100, 80, requires_grad=requires_grad)
    x_lens = torch.tensor([80, 78])
    y, y_lens = freq_mask(x, x_lens)
    assert all(l1 == l2 for l1, l2 in zip(x_lens, y_lens))
    if requires_grad:
        y.sum().backward()


@pytest.mark.parametrize("replace_with_zero", [False, True])
@pytest.mark.parametrize("dim", ["freq", "time"])
def test_MaskAlongAxis_repr(dim, replace_with_zero):
    freq_mask = MaskAlongAxis(
        dim=dim,
        mask_width_range=30,
        num_mask=2,
        replace_with_zero=replace_with_zero,
    )
    print(freq_mask)


@pytest.mark.parametrize("shape", [(2, 100, 40), (2, 3, 100, 40)])
@pytest.mark.parametrize("dim", ["freq", "time"])
def test_MaskAlongAxisVariableMaxWidth_width(dim, shape):
    # The width is a ratio of the masked axis, also for (Batch, Channel, Length, Freq)
    mask = MaskAlongAxisVariableMaxWidth(
        dim=dim, mask_width_ratio_range=(0.2, 0.5), num_mask=1
    )
    seq_len = shape[-2] if dim == "time" else shape[-1]
    for _ in range(10):
        y, _ = mask(torch.ones(*shape))
        assert y.shape == shape
        masked = (y == 0).all(dim=-1 if dim == "time" else -2).sum(dim=-1)
        assert (masked >= int(seq_len * 0.2)).all()
        assert (masked < int(seq_len * 0.5)).all()
