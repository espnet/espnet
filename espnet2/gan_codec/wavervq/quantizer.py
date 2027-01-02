# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""WaveRVQ-only gradient handling, with the shared RVQ left unchanged."""

from typing import Optional

import torch

from espnet2.gan_codec.shared.quantizer.residual_vq import ResidualVectorQuantizer


class WaveRVQQuantizer(ResidualVectorQuantizer):
    """Keep each active quantizer's projection in the reconstruction graph.

    Reuse the shared layers, checkpoint keys, and evaluation/encode/decode APIs.
    Only training aggregation differs: there is no outer output STE. With
    identity projections the reconstruction gradient to the input consequently
    scales with the number of active quantizers. Existing codecs keep their
    original shared quantizer and its identity-gradient outer STE.
    """

    def forward(
        self, x: torch.Tensor, sample_rate: int, bandwidth: Optional[float] = None
    ):
        """Quantize while preserving the per-layer STE and residual detach."""
        if not self.training:
            return super().forward(x, sample_rate, bandwidth)

        count = self.get_num_quantizers_for_bandwidth(sample_rate, bandwidth)
        layers = self.vq.layers[:count]
        if self.quantizer_dropout:
            # Match the shared quantizer's sampling, including full-depth items.
            active = torch.ones(x.shape[0]) * len(self.vq.layers) + 1
            sampled = torch.randint(1, len(self.vq.layers) + 1, (x.shape[0],))
            dropped = int(x.shape[0] * self.quantizer_dropout)
            active[:dropped] = sampled[:dropped]
            active = active.to(x.device)
            layers = self.vq.layers

        residual, quantized_out = x, 0.0
        indices, losses = [], []
        for index, layer in enumerate(layers):
            if self.quantizer_dropout:
                mask = index < active
                quantized, codes, *penalties = layer(residual, mask)
                contribution = quantized * mask[:, None, None]
            else:
                quantized, codes, *penalties = layer(residual)
                contribution = quantized
            residual = residual - quantized.detach()
            quantized_out = quantized_out + contribution
            indices.append(codes)
            losses.append(penalties)

        penalties = [torch.stack(items).mean() for items in zip(*losses)]
        used_bandwidth = torch.tensor(
            count * self.get_bandwidth_per_quantizer(sample_rate)
        ).to(x)
        return quantized_out, torch.stack(indices), used_bandwidth, *penalties
