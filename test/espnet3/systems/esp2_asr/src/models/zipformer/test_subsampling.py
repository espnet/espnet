import pytest
import torch

from espnet3.systems.esp2_asr.src.models.zipformer.subsampling import (
    Conv2dSubsampling,
)


@pytest.mark.parametrize("frames", [9, 10, 57])
def test_output_shape_and_lengths_halve_the_frame_rate(frames):
    module = Conv2dSubsampling(in_channels=16, out_channels=24).eval()
    lengths = torch.tensor([frames, frames - 1])
    out, out_lengths = module(torch.randn(2, frames, 16), lengths)

    assert out.shape == (2, (frames - 7) // 2, 24)
    assert out_lengths.tolist() == [(frames - 7) // 2, (frames - 8) // 2]


def test_too_few_input_channels_are_rejected():
    with pytest.raises(AssertionError):
        Conv2dSubsampling(in_channels=6, out_channels=24)
