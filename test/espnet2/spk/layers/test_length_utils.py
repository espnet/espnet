import pytest
import torch
import torch.nn as nn

from espnet2.spk.layers.length_utils import compute_time_lengths


@pytest.mark.parametrize(
    "layer",
    [
        nn.Conv1d(1, 1, kernel_size=3, dilation=3, padding=1),
        nn.Conv1d(1, 1, kernel_size=5, stride=2),
        nn.Conv2d(1, 1, kernel_size=3, stride=(2, 1), padding=1),
        nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=1),
        nn.MaxPool1d(5),
        nn.MaxPool1d(3, stride=2, padding=1),
    ],
)
def test_compute_time_lengths_matches_layer_output(layer):
    for length in range(11, 40):
        shape = (1, 1, 4, length) if isinstance(layer, nn.Conv2d) else (1, 1, length)
        expected = layer(torch.zeros(shape)).size(-1)
        assert compute_time_lengths(torch.tensor([length]), layer).item() == expected


def test_compute_time_lengths_never_goes_below_zero():
    layer = nn.Conv1d(1, 1, kernel_size=11)
    assert compute_time_lengths(torch.tensor([50, 5]), layer).tolist() == [40, 0]


def test_compute_time_lengths_rejects_unsupported_layer():
    with pytest.raises(TypeError, match="unsupported layer type: Linear"):
        compute_time_lengths(torch.tensor([10]), nn.Linear(2, 2))
