# Copyright 2024 Jiatong Shi
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Iterative waveform-residual SoundStream generator."""

import math
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from typeguard import typechecked

from espnet2.gan_codec.shared.decoder.seanet import SEANetDecoder
from espnet2.gan_codec.shared.encoder.seanet import SEANetEncoder
from espnet2.gan_codec.wavervq.inference import WaveRVQInferenceMixin
from espnet2.gan_codec.wavervq.quantizer import WaveRVQQuantizer


class WaveRVQSoundStreamGenerator(WaveRVQInferenceMixin, nn.Module):
    """Quantize and reconstruct the residual waveform at each iteration."""

    @typechecked
    def __init__(
        self,
        sample_rate: int = 24000,
        hidden_dim: int = 128,
        encdec_channels: int = 1,
        encdec_n_filters: int = 32,
        encdec_n_residual_layers: int = 1,
        encdec_ratios: List[int] = [8, 5, 4, 2],
        encdec_activation: str = "ELU",
        encdec_activation_params: Dict[str, Any] = {"alpha": 1.0},
        encdec_norm: str = "weight_norm",
        encdec_norm_params: Dict[str, Any] = {},
        encdec_kernel_size: int = 7,
        encdec_residual_kernel_size: int = 7,
        encdec_last_kernel_size: int = 7,
        encdec_dilation_base: int = 2,
        encdec_causal: bool = False,
        encdec_pad_mode: str = "reflect",
        encdec_true_skip: bool = False,
        encdec_compress: int = 2,
        encdec_lstm: int = 2,
        decoder_trim_right_ratio: float = 1.0,
        decoder_final_activation: Optional[str] = None,
        decoder_final_activation_params: Optional[dict] = None,
        quantizer_codebook_dim: Optional[int] = None,
        quantizer_n_q: int = 8,
        quantizer_n_iter: int = 1,
        strides: List[int] = [5, 4, 3, 2, 2],
        quantizer_bins: int = 1024,
        quantizer_decay: float = 0.99,
        quantizer_kmeans_init: bool = True,
        quantizer_kmeans_iters: int = 50,
        quantizer_threshold_ema_dead_code: int = 2,
        quantizer_target_bandwidth: List[float] = [3.0, 6.0],
        param_share: bool = True,
    ):
        """Initialize the iterative SoundStream generator.

        Args:
            sample_rate: Input waveform sampling rate, in Hz.
            hidden_dim: Dimension of the encoder output.
            quantizer_codebook_dim: Codebook vector dimension. None uses hidden_dim.
                When the dimensions match, the projections are identities and
                reconstruction gradients to the encoder scale with the active
                quantizer count, changing their balance with commitment gradients.
            quantizer_n_q: Maximum number of quantizers per waveform iteration.
            quantizer_n_iter: Number of waveform-residual iterations.
            quantizer_target_bandwidth: Training bandwidth options in kb/s per
                iteration. A value of -1 uses all quantizers in each iteration.
            param_share: Share encoder and decoder weights across iterations.
                Each iteration has its own quantizer in either configuration.
        """
        super().__init__()

        self.param_share = param_share
        # Initialize encoder
        if param_share:
            self.encoder = SEANetEncoder(
                channels=encdec_channels,
                dimension=hidden_dim,
                n_filters=encdec_n_filters,
                n_residual_layers=encdec_n_residual_layers,
                ratios=encdec_ratios,
                activation=encdec_activation,
                activation_params=encdec_activation_params,
                norm=encdec_norm,
                norm_params=encdec_norm_params,
                kernel_size=encdec_kernel_size,
                residual_kernel_size=encdec_residual_kernel_size,
                last_kernel_size=encdec_last_kernel_size,
                dilation_base=encdec_dilation_base,
                causal=encdec_causal,
                pad_mode=encdec_pad_mode,
                true_skip=encdec_true_skip,
                compress=encdec_compress,
                lstm=encdec_lstm,
            )
        else:
            self.encoder = nn.ModuleList(
                [
                    SEANetEncoder(
                        channels=encdec_channels,
                        dimension=hidden_dim,
                        n_filters=encdec_n_filters,
                        n_residual_layers=encdec_n_residual_layers,
                        ratios=encdec_ratios,
                        activation=encdec_activation,
                        activation_params=encdec_activation_params,
                        norm=encdec_norm,
                        norm_params=encdec_norm_params,
                        kernel_size=encdec_kernel_size,
                        residual_kernel_size=encdec_residual_kernel_size,
                        last_kernel_size=encdec_last_kernel_size,
                        dilation_base=encdec_dilation_base,
                        causal=encdec_causal,
                        pad_mode=encdec_pad_mode,
                        true_skip=encdec_true_skip,
                        compress=encdec_compress,
                        lstm=encdec_lstm,
                    )
                    for _ in range(quantizer_n_iter)
                ]
            )

        # codebook_dim in ResidualVectorQuantizer has a default value
        # of 512. If not provided it will always take that value
        # irrespective of hidden_dim
        quantizer_codebook_dim = (
            quantizer_codebook_dim if quantizer_codebook_dim is not None else hidden_dim
        )

        # Initialize quantizer
        self.quantizer = nn.ModuleList(
            [
                WaveRVQQuantizer(
                    dimension=hidden_dim,
                    codebook_dim=quantizer_codebook_dim,
                    n_q=quantizer_n_q,
                    bins=quantizer_bins,
                    decay=quantizer_decay,
                    kmeans_init=quantizer_kmeans_init,
                    kmeans_iters=quantizer_kmeans_iters,
                    threshold_ema_dead_code=quantizer_threshold_ema_dead_code,
                )
                for _ in range(quantizer_n_iter)
            ]
        )

        self.n_q = quantizer_n_q
        self.n_iter = quantizer_n_iter

        self.target_bandwidths = quantizer_target_bandwidth
        self.sample_rate = sample_rate
        self.frame_rate = math.ceil(sample_rate / np.prod(encdec_ratios))
        self.downsample_rate = np.prod(encdec_ratios)

        # Initialize decoder
        if param_share:
            self.decoder = SEANetDecoder(
                channels=encdec_channels,
                dimension=hidden_dim,
                n_filters=encdec_n_filters,
                n_residual_layers=encdec_n_residual_layers,
                ratios=encdec_ratios,
                activation=encdec_activation,
                activation_params=encdec_activation_params,
                norm=encdec_norm,
                norm_params=encdec_norm_params,
                kernel_size=encdec_kernel_size,
                residual_kernel_size=encdec_residual_kernel_size,
                last_kernel_size=encdec_last_kernel_size,
                dilation_base=encdec_dilation_base,
                causal=encdec_causal,
                pad_mode=encdec_pad_mode,
                true_skip=encdec_true_skip,
                compress=encdec_compress,
                lstm=encdec_lstm,
                trim_right_ratio=decoder_trim_right_ratio,
                final_activation=decoder_final_activation,
                final_activation_params=decoder_final_activation_params,
            )
        else:
            self.decoder = nn.ModuleList(
                [
                    SEANetDecoder(
                        channels=encdec_channels,
                        dimension=hidden_dim,
                        n_filters=encdec_n_filters,
                        n_residual_layers=encdec_n_residual_layers,
                        ratios=encdec_ratios,
                        activation=encdec_activation,
                        activation_params=encdec_activation_params,
                        norm=encdec_norm,
                        norm_params=encdec_norm_params,
                        kernel_size=encdec_kernel_size,
                        residual_kernel_size=encdec_residual_kernel_size,
                        last_kernel_size=encdec_last_kernel_size,
                        dilation_base=encdec_dilation_base,
                        causal=encdec_causal,
                        pad_mode=encdec_pad_mode,
                        true_skip=encdec_true_skip,
                        compress=encdec_compress,
                        lstm=encdec_lstm,
                        trim_right_ratio=decoder_trim_right_ratio,
                        final_activation=decoder_final_activation,
                        final_activation_params=decoder_final_activation_params,
                    )
                    for _ in range(quantizer_n_iter)
                ]
            )

        # quantization loss
        self.l1_quantization_loss = torch.nn.L1Loss(reduction="mean")
        self.l2_quantization_loss = torch.nn.MSELoss(reduction="mean")

    def forward(self, x: torch.Tensor, use_dual_decoder: bool = False):
        """Soundstream forward propagation.

        Args:
            x (torch.Tensor): Input tensor of shape (B, 1, T).
            use_dual_decoder (bool): Whether to use dual decoder for encoder out
        Returns:
            torch.Tensor: resynthesized audio with the original input length.
            torch.Tensor: commitment loss.
            torch.Tensor: quantization loss
            torch.Tensor: resynthesized audio from encoder.
        """

        max_idx = len(self.target_bandwidths) - 1

        # randomly pick up one bandwidth
        bw = self.target_bandwidths[random.randint(0, max_idx)]

        all_commit_losses = []
        all_quant_losses = []

        num_samples = x.size(-1)
        pad_length = self.get_pad_length(num_samples)
        residual = F.pad(x, (0, pad_length)) if pad_length else x
        resyn_audio = 0.0
        for i in range(self.n_iter):
            if self.param_share:
                encoder_out = self.encoder(residual)
            else:
                encoder_out = self.encoder[i](residual)
            quantized, _, _, commit_loss = self.quantizer[i](
                encoder_out, self.frame_rate, bw
            )

            quant_loss = self.l1_quantization_loss(
                encoder_out, quantized.detach()
            ) + self.l2_quantization_loss(encoder_out, quantized.detach())

            if self.param_share:
                decoder_out = self.decoder(quantized)
            else:
                decoder_out = self.decoder[i](quantized)

            residual = residual - decoder_out
            resyn_audio = resyn_audio + decoder_out

            all_commit_losses.append(commit_loss)
            all_quant_losses.append(quant_loss)

        commit_loss = torch.mean(torch.stack(all_commit_losses))
        quantization_loss = torch.mean(torch.stack(all_quant_losses))

        if use_dual_decoder:
            raise NotImplementedError
        else:
            resyn_audio_real = None
        resyn_audio = resyn_audio[..., :num_samples]
        return resyn_audio, commit_loss, quantization_loss, resyn_audio_real
