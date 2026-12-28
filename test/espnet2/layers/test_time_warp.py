import pytest
import torch

from espnet2.layers.time_warp import TimeWarp


@pytest.mark.parametrize("x_lens", [None, torch.tensor([80, 78])])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_TimeWarp(x_lens, requires_grad):
    time_warp = TimeWarp(window=10)
    x = torch.randn(2, 100, 80, requires_grad=requires_grad)
    y, y_lens = time_warp(x, x_lens)
    if x_lens is not None:
        assert all(l1 == l2 for l1, l2 in zip(x_lens, y_lens))
    if requires_grad:
        y.sum().backward()


def test_TimeWarp_repr():
    time_warp = TimeWarp(window=10)
    print(time_warp)


@pytest.mark.parametrize("x_lens", [None, torch.tensor([100, 60])])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_TimeWarp_multi_channel(x_lens, requires_grad):
    """Each channel of (Batch, Channel, Time, Freq) is warped as 3-D input is."""
    time_warp = TimeWarp(window=10)
    x = torch.randn(2, 3, 100, 8)
    x[1, :, 60:] = 0

    torch.manual_seed(0)
    y, _ = time_warp(x.clone().requires_grad_(requires_grad), x_lens)
    assert y.shape == x.shape
    assert not torch.equal(y, x)
    for ch in range(x.size(1)):
        torch.manual_seed(0)
        expected, _ = time_warp(x[:, ch].clone(), x_lens)
        torch.testing.assert_close(y[:, ch], expected)
    if x_lens is not None:
        # The padding is not warped into the utterance
        assert (y[1, :, 60:] == 0).all()
    if requires_grad:
        y.sum().backward()
