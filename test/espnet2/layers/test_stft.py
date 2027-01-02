import pytest
import torch

from espnet2.layers.stft import Stft


def test_repr():
    print(Stft())


def test_forward():
    layer = Stft(win_length=4, hop_length=2, n_fft=4)
    x = torch.randn(2, 30)
    y, _ = layer(x)
    assert y.shape == (2, 16, 3, 2)
    y, ylen = layer(x, torch.tensor([30, 15], dtype=torch.long))
    assert (ylen == torch.tensor((16, 8), dtype=torch.long)).all()


@pytest.mark.parametrize("channels", [None, 2])
@pytest.mark.parametrize(
    "n_fft,win_length,hop_length",
    [
        (8, 8, 2),
        (256, 200, 80),
        (401, 401, 160),
        (512, 400, 128),
        (2048, 1200, 480),
    ],
)
def test_centered_mixed_lengths_match_singletons(
    channels, n_fft, win_length, hop_length
):
    layer = Stft(n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    pad = n_fft // 2
    width = 6 * pad + 6
    lengths = torch.tensor([width, 3 * pad, width - 2])
    shape = (3, width) if channels is None else (3, width, channels)
    waveforms = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    for row, length in zip(waveforms, lengths):
        row[length:] = 0
    waveforms.requires_grad_()

    mixed, frames = layer(waveforms, lengths)
    independent_power = 0
    for index, (length, frame_count) in enumerate(zip(lengths, frames)):
        singleton, _ = layer(waveforms[index : index + 1, :length])
        torch.testing.assert_close(mixed[index, :frame_count], singleton[0])
        assert torch.count_nonzero(mixed[index, frame_count:]) == 0
        padded_singleton, padded_frames = layer(
            waveforms[index : index + 1], lengths[index : index + 1]
        )
        torch.testing.assert_close(padded_frames, frames[index : index + 1])
        torch.testing.assert_close(padded_singleton[0, :frame_count], singleton[0])
        assert torch.count_nonzero(padded_singleton[0, frame_count:]) == 0

        independent_power = independent_power + singleton.square().sum()

    mixed_gradient = torch.autograd.grad(mixed.square().sum(), waveforms)[0]
    independent_gradient = torch.autograd.grad(independent_power, waveforms)[0]
    torch.testing.assert_close(
        mixed_gradient, independent_gradient, atol=1e-5, rtol=1e-5
    )


def test_centered_too_short_to_reflect_keeps_batch_padding():
    layer = Stft(n_fft=8, hop_length=2)
    waveforms = torch.randn(2, 20, generator=torch.Generator().manual_seed(1))
    waveforms[1, 4:] = 0
    original, _ = layer(waveforms)
    mixed, frames = layer(waveforms, torch.tensor([20, 4]))
    torch.testing.assert_close(mixed[1, : frames[1]], original[1, : frames[1]])


def test_backward_leaf_in():
    layer = Stft()
    x = torch.randn(2, 400, requires_grad=True)
    y, _ = layer(x)
    y.sum().backward()


def test_backward_not_leaf_in():
    layer = Stft()
    x = torch.randn(2, 400, requires_grad=True)
    x = x + 2
    y, _ = layer(x)
    y.sum().backward()


def test_inverse():
    layer = Stft()
    x = torch.randn(2, 400, requires_grad=True)
    y, _ = layer(x)
    x_lengths = torch.IntTensor([400, 300])
    raw, _ = layer.inverse(y, x_lengths)
    raw, _ = layer.inverse(y)


def test_librosa_stft():
    mkl_is_available = torch.backends.mkl.is_available()
    if not mkl_is_available:
        raise RuntimeError("MKL is not available.")

    layer = Stft()
    layer.eval()
    x = torch.randn(2, 16000, device="cpu")
    y_torch, _ = layer(x)
    torch._C.has_mkl = False
    y_librosa, _ = layer(x)
    assert torch.allclose(y_torch, y_librosa, atol=7e-6)
    torch._C.has_mkl = True
