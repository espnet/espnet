# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Shared inference for iterative waveform residual quantization."""

import math
from numbers import Real
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class WaveRVQInferenceMixin:
    """Encode streams in iteration-major, then quantizer-major order.

    Codes use ESPnet's ``(streams, batch, frames)`` layout. Save the selected
    iteration count alongside codes: their shape alone cannot distinguish
    fewer iterations from fewer quantizers per iteration. Decode defaults to
    all configured iterations, so pass ``target_iter`` for partial encodings.
    These methods are intended for inference with initialized codebooks.
    """

    def _resolve_iterations(self, target_iter: Optional[int]) -> int:
        if target_iter is None:
            return self.n_iter
        if (
            isinstance(target_iter, bool)
            or not isinstance(target_iter, Real)
            or not math.isfinite(target_iter)
            or int(target_iter) != target_iter
            or not 1 <= target_iter <= self.n_iter
        ):
            raise ValueError(f"target_iter must be an integer in [1, {self.n_iter}]")
        return int(target_iter)

    def _resolve_bandwidth(self, target_bw: Optional[float]) -> float:
        bandwidth = self.target_bandwidths[-1] if target_bw is None else target_bw
        if (
            isinstance(bandwidth, bool)
            or not isinstance(bandwidth, Real)
            or not math.isfinite(bandwidth)
            or (bandwidth <= 0 and bandwidth != -1)
        ):
            raise ValueError("target_bw must be positive or -1 for all quantizers")
        return bandwidth

    def _iteration_modules(self, index):
        encoder = (
            self.encoder[index]
            if isinstance(self.encoder, nn.ModuleList)
            else self.encoder
        )
        decoder = (
            self.decoder[index]
            if isinstance(self.decoder, nn.ModuleList)
            else self.decoder
        )
        return encoder, decoder

    def get_pad_length(self, length, downsample_rate=None):
        """Return right padding needed to reach a whole codec frame."""
        stride = int(
            self.downsample_rate if downsample_rate is None else downsample_rate
        )
        return (-length) % stride

    def _encode(
        self,
        x: torch.Tensor,
        target_bw: Optional[float],
        target_iter: Optional[int],
        *,
        return_waveform: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        iterations = self._resolve_iterations(target_iter)
        bandwidth = self._resolve_bandwidth(target_bw)
        if x.ndim != 3 or any(size == 0 for size in x.shape):
            raise ValueError(
                "audio must have nonempty (batch, channels, samples) shape"
            )
        residual = F.pad(x, (0, self.get_pad_length(x.size(-1))))
        reconstructed = torch.zeros_like(residual) if return_waveform else None
        all_codes = []
        for index in range(iterations):
            encoder, decoder = self._iteration_modules(index)
            quantizer = self.quantizer[index]
            codes = quantizer.encode(encoder(residual), self.frame_rate, bandwidth)
            all_codes.append(codes)
            if not return_waveform and index == iterations - 1:
                break
            decoded = decoder(quantizer.decode(codes))
            residual = residual - decoded
            if reconstructed is not None:
                reconstructed = reconstructed + decoded
        return torch.cat(all_codes, dim=0), reconstructed

    def encode(
        self,
        x: torch.Tensor,
        target_bw: Optional[float] = None,
        target_iter: Optional[int] = None,
    ) -> torch.Tensor:
        """Encode audio; ``target_bw`` is the bandwidth of each iteration.

        ``None`` uses the last configured bandwidth. ``-1`` uses every
        quantizer. Returns integer codes of shape ``(streams, batch, frames)``.
        """
        codes, _ = self._encode(x, target_bw, target_iter, return_waveform=False)
        return codes

    def decode(
        self, codes: torch.Tensor, target_iter: Optional[int] = None
    ) -> torch.Tensor:
        """Decode codes with the iteration count used during encoding.

        Omitting ``target_iter`` selects all configured iterations. Waveform
        length includes frame padding, since codes do not store sample length.
        """
        iterations = self._resolve_iterations(target_iter)
        if codes.ndim != 3 or any(size == 0 for size in codes.shape):
            raise ValueError("codes must have nonempty (streams, batch, frames) shape")
        if codes.dtype not in (torch.int32, torch.int64):
            raise ValueError("codes must contain integer indices")
        if codes.size(0) % iterations:
            raise ValueError("stream count must be divisible by target_iter")
        quantizers = codes.size(0) // iterations
        if not 1 <= quantizers <= self.n_q:
            raise ValueError(f"quantizers per iteration must be in [1, {self.n_q}]")
        all_codes = codes.reshape(iterations, quantizers, *codes.shape[1:])
        reconstructed = None
        for index, iteration_codes in enumerate(all_codes):
            _, decoder = self._iteration_modules(index)
            decoded = decoder(self.quantizer[index].decode(iteration_codes))
            reconstructed = (
                decoded if reconstructed is None else reconstructed + decoded
            )
        return reconstructed

    def reconstruct(
        self,
        x: torch.Tensor,
        target_bw: Optional[float] = None,
        target_iter: Optional[int] = None,
    ) -> torch.Tensor:
        """Reconstruct audio without repeating the decoders used by encode."""
        _, reconstructed = self._encode(x, target_bw, target_iter, return_waveform=True)
        assert reconstructed is not None
        return reconstructed[..., : x.size(-1)]
