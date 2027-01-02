# Copyright 2024 Jiatong Shi
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""GAN-based Neural Codec abstrast class."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Union

import torch


class AbsGANCodec(ABC, torch.nn.Module):
    """GAN-based Neural Codec model abstract class."""

    @abstractmethod
    def meta_info(self) -> Dict[str, Any]:
        """Return meta information of the codec."""
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        forward_generator,
        *args,
        **kwargs,
    ) -> Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor], int]]:
        """Return generator or discriminator loss."""
        raise NotImplementedError

    @abstractmethod
    def encode(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """Return encoded codecs from waveform."""
        raise NotImplementedError

    @abstractmethod
    def decode(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """Return decoded waveform from codecs."""
        raise NotImplementedError

    def reconstruct(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Encode/decode arbitrary-length audio and remove frame padding.

        This inference-only convenience method leaves codec training unchanged.
        Iterative codecs can override it to reuse intermediate reconstructions.
        """
        if x.ndim != 3 or any(size == 0 for size in x.shape):
            raise ValueError(
                "audio must have nonempty (batch, channels, samples) shape"
            )
        target_iter = kwargs.pop("target_iter", None)
        if target_iter is not None and (
            type(target_iter) is not int or target_iter != 1
        ):
            raise ValueError("non-iterative codecs only accept target_iter=None or 1")
        length = x.size(-1)
        stride = int(self.meta_info()["frame_shift"])
        padded = torch.nn.functional.pad(x, (0, (-length) % stride))
        return self.decode(self.encode(padded, **kwargs))[..., :length]
