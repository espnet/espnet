# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Inference helpers for non-iterative codec generators."""

import torch
from torch.nn import functional as F


class CodecInferenceMixin:
    """Reconstruct with existing encode/decode operations and exact trimming."""

    def get_pad_length(self, length, downsample_rate=None):
        """Return padding to a whole encoder frame."""
        stride = self.downsample_rate if downsample_rate is None else downsample_rate
        return (-length) % int(stride)

    def reconstruct(self, x: torch.Tensor, target_bw=None, target_iter=None):
        """Accept legacy baseline iteration labels 0/1, without iterating."""
        if target_iter not in (None, 0, 1):
            raise ValueError("non-iterative codecs only accept target_iter 0 or 1")
        if x.ndim != 3 or any(size == 0 for size in x.shape):
            raise ValueError(
                "audio must have nonempty (batch, channels, samples) shape"
            )
        length = x.size(-1)
        padded = F.pad(x, (0, self.get_pad_length(length)))
        return self.decode(self.encode(padded, target_bw=target_bw))[..., :length]
