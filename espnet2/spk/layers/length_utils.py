"""Helpers to track valid frame counts through speaker encoders."""

from typing import Union

import torch
import torch.nn as nn


def compute_time_lengths(
    lengths: torch.Tensor, layer: Union[nn.Conv1d, nn.Conv2d, nn.MaxPool1d]
) -> torch.Tensor:
    """Return the valid output length of each sequence after ``layer``.

    Time is the last axis of ``layer``'s input, as in the speaker encoders.

    Args:
        lengths: (Batch,) valid input lengths.
        layer: Convolution or max pooling applied along time.

    Returns:
        (Batch,) valid output lengths, never below zero.
    """
    if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
        kernel_size = layer.kernel_size[-1]
        stride = layer.stride[-1]
        padding = layer.padding[-1]
        dilation = layer.dilation[-1]
    elif isinstance(layer, nn.MaxPool1d):
        kernel_size, stride, padding, dilation = (
            layer.kernel_size,
            layer.stride,
            layer.padding,
            layer.dilation,
        )
    else:
        raise TypeError(f"unsupported layer type: {type(layer).__name__}")
    lengths = (
        torch.div(
            lengths + 2 * padding - dilation * (kernel_size - 1) - 1,
            stride,
            rounding_mode="floor",
        )
        + 1
    )
    return lengths.clamp(min=0)
