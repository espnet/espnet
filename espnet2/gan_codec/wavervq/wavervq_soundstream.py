# Copyright 2024 Jiatong Shi
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""SoundStream codec with iterative waveform-residual quantization."""

from typing import Any, Dict

import torch
from typeguard import typechecked

from espnet2.gan_codec.abs_gan_codec import AbsGANCodec
from espnet2.gan_codec.shared.loss.freq_loss import MultiScaleMelSpectrogramLoss
from espnet2.gan_codec.shared.loss.loss_balancer import EMA, Balancer
from espnet2.gan_codec.soundstream.soundstream import SoundStreamDiscriminator
from espnet2.gan_codec.wavervq.soundstream_generator import WaveRVQSoundStreamGenerator
from espnet2.gan_tts.hifigan.loss import (
    DiscriminatorAdversarialLoss,
    FeatureMatchLoss,
    GeneratorAdversarialLoss,
)
from espnet2.torch_utils.device_funcs import force_gatherable


class _WaveRVQNormEMA(EMA):
    """Use a unit denominator for a zero norm while preserving the EMA."""

    def __call__(self, stats: dict, weight: int = 1) -> Dict[str, torch.Tensor]:
        norms = super().__call__(stats, weight)
        return {name: norm.masked_fill(norm == 0, 1.0) for name, norm in norms.items()}


class WaveRVQSoundStream(AbsGANCodec):
    """WaveRVQ-based SoundStream model."""

    @typechecked
    def __init__(
        self,
        apply_enhancement: bool = False,
        sampling_rate: int = 24000,
        generator_params: Dict[str, Any] = {
            "hidden_dim": 128,
            "encdec_channels": 1,
            "encdec_n_filters": 32,
            "encdec_n_residual_layers": 1,
            "encdec_ratios": [8, 5, 4, 2],
            "encdec_activation": "ELU",
            "encdec_activation_params": {"alpha": 1.0},
            "encdec_norm": "weight_norm",
            "encdec_norm_params": {},
            "encdec_kernel_size": 7,
            "encdec_residual_kernel_size": 7,
            "encdec_last_kernel_size": 7,
            "encdec_dilation_base": 2,
            "encdec_causal": False,
            "encdec_pad_mode": "reflect",
            "encdec_true_skip": False,
            "encdec_compress": 2,
            "encdec_lstm": 2,
            "decoder_trim_right_ratio": 1.0,
            "decoder_final_activation": None,
            "decoder_final_activation_params": None,
            "quantizer_codebook_dim": 24,
            "quantizer_n_q": 4,
            "quantizer_n_iter": 1,
            "strides": [5, 4, 3, 2, 2],
            "quantizer_bins": 1024,
            "quantizer_decay": 0.99,
            "quantizer_kmeans_init": True,
            "quantizer_kmeans_iters": 50,
            "quantizer_threshold_ema_dead_code": 2,
            "quantizer_target_bandwidth": [1.5, 3.0],
            "param_share": True,
        },
        discriminator_params: Dict[str, Any] = {
            "scales": 3,
            "scale_downsample_pooling": "AvgPool1d",
            "scale_downsample_pooling_params": {
                "kernel_size": 4,
                "stride": 2,
                "padding": 2,
            },
            "scale_discriminator_params": {
                "in_channels": 1,
                "out_channels": 1,
                "kernel_sizes": [15, 41, 5, 3],
                "channels": 128,
                "max_downsample_channels": 1024,
                "max_groups": 16,
                "bias": True,
                "downsample_scales": [2, 2, 4, 4, 1],
                "nonlinear_activation": "LeakyReLU",
                "nonlinear_activation_params": {"negative_slope": 0.1},
            },
            "scale_follow_official_norm": False,
            "complexstft_discriminator_params": {
                "in_channels": 1,
                "channels": 32,
                "strides": ((1, 2), (2, 2), (1, 2), (2, 2), (1, 2), (2, 2)),
                "chan_mults": (1, 2, 4, 4, 8, 8),
                "n_fft": 1024,
                "hop_length": 256,
                "win_length": 1024,
                "stft_normalized": False,
                "logits_abs": True,
            },
        },
        generator_adv_loss_params: Dict[str, Any] = {
            "average_by_discriminators": False,
            "loss_type": "mse",
        },
        discriminator_adv_loss_params: Dict[str, Any] = {
            "average_by_discriminators": False,
            "loss_type": "mse",
        },
        use_feat_match_loss: bool = True,
        feat_match_loss_params: Dict[str, Any] = {
            "average_by_discriminators": False,
            "average_by_layers": False,
            "include_final_outputs": True,
        },
        use_mel_loss: bool = True,
        mel_loss_params: Dict[str, Any] = {
            "fs": 24000,
            "range_start": 6,
            "range_end": 11,
            "window": "hann",
            "n_mels": None,
            "fmin": 0,
            "fmax": None,
            "log_base": None,
        },
        use_dual_decoder: bool = False,
        lambda_quantization: float = 1.0,
        lambda_reconstruct: float = 1.0,
        lambda_commit: float = 1.0,
        lambda_adv: float = 1.0,
        lambda_feat_match: float = 2.0,
        lambda_mel: float = 45.0,
        cache_generator_outputs: bool = False,
        use_loss_balancer: bool = False,
        balance_ema_decay: float = 0.99,
    ):
        """Initialize the WaveRVQ SoundStream codec for reconstruction.

        The default codebook dimension of 24 matches the SoundStream
        experiments in Section IV-C of the WaveRVQ paper.

        Args:
            apply_enhancement: Must be False for this codec's reconstruction path.
            sampling_rate: Input waveform sampling rate, in Hz.
            generator_params: Settings for WaveRVQSoundStreamGenerator, including
                waveform iterations, quantizers per iteration, parameter sharing,
                and per-iteration bandwidth targets.
            discriminator_params: Settings for the SoundStream discriminator.
            use_dual_decoder: Must be False.
        """
        if apply_enhancement:
            raise ValueError("WaveRVQ does not support apply_enhancement=True")
        if use_dual_decoder:
            raise ValueError("WaveRVQ does not support use_dual_decoder=True")
        super().__init__()
        self.apply_enhancement = apply_enhancement
        generator_params = {**generator_params, "sample_rate": sampling_rate}
        self.generator = WaveRVQSoundStreamGenerator(**generator_params)
        self.discriminator = SoundStreamDiscriminator(**discriminator_params)
        self.generator_adv_loss = GeneratorAdversarialLoss(**generator_adv_loss_params)
        self.generator_reconstruct_loss = torch.nn.L1Loss(reduction="mean")
        self.discriminator_adv_loss = DiscriminatorAdversarialLoss(
            **discriminator_adv_loss_params
        )
        self.use_feat_match_loss = use_feat_match_loss
        if self.use_feat_match_loss:
            self.feat_match_loss = FeatureMatchLoss(**feat_match_loss_params)
        self.use_mel_loss = use_mel_loss
        mel_loss_params = {**mel_loss_params, "fs": sampling_rate}
        if self.use_mel_loss:
            self.mel_loss = MultiScaleMelSpectrogramLoss(**mel_loss_params)
        self.use_dual_decoder = use_dual_decoder
        if self.use_dual_decoder:
            assert self.use_mel_loss, "only use dual decoder with Mel loss"
        self.lambda_quantization = lambda_quantization
        self.lambda_reconstruct = lambda_reconstruct
        self.lambda_commit = lambda_commit
        self.lambda_adv = lambda_adv
        if self.use_feat_match_loss:
            self.lambda_feat_match = lambda_feat_match
        if self.use_mel_loss:
            self.lambda_mel = lambda_mel
        self.cache_generator_outputs = cache_generator_outputs
        self._cache = None
        self.fs = sampling_rate
        self.num_streams = self.generator.n_q * self.generator.n_iter
        self.frame_shift = int(self.generator.downsample_rate)
        self.code_size_per_stream = [
            self.generator.quantizer[0].bins
        ] * self.num_streams
        if use_loss_balancer:
            self.loss_balancer = Balancer(
                ema_decay=balance_ema_decay, per_batch_item=True
            )
            self.loss_balancer.averager = _WaveRVQNormEMA(
                self.loss_balancer.averager.ema_decay
            )
        else:
            self.loss_balancer = None

    def meta_info(self) -> Dict[str, Any]:
        return {
            "fs": self.fs,
            "num_streams": self.num_streams,
            "frame_shift": self.frame_shift,
            "code_size_per_stream": self.code_size_per_stream,
        }

    def forward(
        self, audio: torch.Tensor, forward_generator: bool = True, **kwargs
    ) -> Dict[str, Any]:
        """Perform generator forward.

        Args:
            audio (Tensor): Audio waveform tensor (B, T_wav).
            forward_generator (bool): Whether to forward generator.

        Returns:
            Dict[str, Any]:
                - loss (Tensor): Loss scalar tensor.
                - stats (Dict[str, float]): Statistics to be monitored.
                - weight (Tensor): Weight tensor to summarize losses.
                - optim_idx (int): Optimizer index (0 for G and 1 for D).

        """
        if forward_generator:
            return self._forward_generator(audio=audio, **kwargs)
        else:
            return self._forward_discrminator(audio=audio, **kwargs)

    def _get_generator_outputs(self, audio: torch.Tensor, generator_turn: bool):
        """Reuse a generator result once, for the other turn on the same audio."""
        use_cache = self.training and self.cache_generator_outputs
        cache = self._cache
        self._cache = None
        if use_cache and cache is not None:
            cached_audio, cached_generator_turn, outputs = cache
            if cached_audio is audio and cached_generator_turn != generator_turn:
                return outputs

        outputs = self.generator(
            audio.unsqueeze(1), use_dual_decoder=self.use_dual_decoder
        )
        if use_cache:
            self._cache = (audio, generator_turn, outputs)
        return outputs

    def _forward_generator(self, audio: torch.Tensor, **kwargs) -> Dict[str, Any]:
        """Perform generator forward.

        Args:
            audio (Tensor): Audio waveform tensor (B, T_wav).

        Returns:
            Dict[str, Any]:
                - loss (Tensor): Loss scalar tensor.
                - stats (Dict[str, float]): Statistics to be monitored.
                - weight (Tensor): Weight tensor to summarize losses.
                - optim_idx (int): Optimizer index (0 for G and 1 for D).

        """
        batch_size = audio.size(0)
        input_audio = audio
        audio = audio.unsqueeze(1)
        if self.apply_enhancement:
            ref_audio = kwargs["speech_ref1"].unsqueeze(1)
            assert (
                audio.shape == ref_audio.shape
            ), "Length mismatch between input and reference audio"
        else:
            ref_audio = audio
        audio_hat, codec_commit_loss, quantization_loss, audio_hat_real = (
            self._get_generator_outputs(input_audio, generator_turn=True)
        )
        p_hat = self.discriminator(audio_hat)
        with torch.no_grad():
            p = self.discriminator(ref_audio)
        adv_loss = self.generator_adv_loss(p_hat)
        adv_loss = adv_loss * self.lambda_adv
        codec_commit_loss = codec_commit_loss * self.lambda_commit
        codec_quantization_loss = quantization_loss * self.lambda_quantization
        reconstruct_loss = (
            self.generator_reconstruct_loss(ref_audio, audio_hat)
            * self.lambda_reconstruct
        )
        codec_loss = codec_commit_loss + codec_quantization_loss
        loss = adv_loss + codec_loss + reconstruct_loss
        stats = dict(
            adv_loss=adv_loss.item(),
            codec_loss=codec_loss.item(),
            codec_commit_loss=codec_commit_loss.item(),
            codec_quantization_loss=codec_quantization_loss.item(),
            reconstruct_loss=reconstruct_loss.item(),
        )
        if self.use_feat_match_loss:
            feat_match_loss = self.feat_match_loss(p_hat, p)
            feat_match_loss = feat_match_loss * self.lambda_feat_match
            loss = loss + feat_match_loss
            stats.update(feat_match_loss=feat_match_loss.item())
        if self.use_mel_loss:
            mel_loss = self.mel_loss(audio_hat, ref_audio)
            mel_loss = self.lambda_mel * mel_loss
            loss = loss + mel_loss
            stats.update(mel_loss=mel_loss.item())
            if self.use_dual_decoder:
                mel_loss_real = self.mel_loss(audio_hat_real, ref_audio)
                mel_loss_real = self.lambda_mel * mel_loss_real
                loss = loss + mel_loss_real
                stats.update(mel_loss_real=mel_loss_real.item())
        stats.update(loss=loss.item())
        if self.loss_balancer is not None and self.training:
            balanced_losses = {}
            if self.lambda_reconstruct != 0:
                balanced_losses["reconstruct"] = reconstruct_loss
            if self.lambda_adv != 0:
                balanced_losses["adv"] = adv_loss
            if self.use_feat_match_loss and self.lambda_feat_match != 0:
                balanced_losses["feat_match"] = feat_match_loss
            if self.use_mel_loss and self.lambda_mel != 0:
                balanced_losses["mel"] = mel_loss
            loss = codec_loss
            if balanced_losses:
                balanced_loss, norm_stats = self.loss_balancer(
                    balanced_losses, audio_hat
                )
                stats.update(norm_stats)
                loss = sum(balanced_loss.values()) + codec_loss
            if self.use_mel_loss and self.use_dual_decoder:
                loss = loss + mel_loss_real
        loss, stats, weight = force_gatherable((loss, stats, batch_size), loss.device)
        return {"loss": loss, "stats": stats, "weight": weight, "optim_idx": 0}

    def _forward_discrminator(self, audio: torch.Tensor, **kwargs) -> Dict[str, Any]:
        """Perform generator forward.

        Args:
            audio (Tensor): Audio waveform tensor (B, T_wav).

        Returns:
            Dict[str, Any]:
                - loss (Tensor): Loss scalar tensor.
                - stats (Dict[str, float]): Statistics to be monitored.
                - weight (Tensor): Weight tensor to summarize losses.
                - optim_idx (int): Optimizer index (0 for G and 1 for D).

        """
        batch_size = audio.size(0)
        input_audio = audio
        audio = audio.unsqueeze(1)
        if self.apply_enhancement:
            ref_audio = kwargs["speech_ref1"].unsqueeze(1)
            assert (
                audio.shape == ref_audio.shape
            ), "Length mismatch between input and reference audio"
        else:
            ref_audio = audio
        audio_hat, _, _, _ = self._get_generator_outputs(
            input_audio, generator_turn=False
        )
        p_hat = self.discriminator(audio_hat.detach())
        p = self.discriminator(ref_audio)
        real_loss, fake_loss = self.discriminator_adv_loss(p_hat, p)
        loss = real_loss + fake_loss
        stats = dict(
            discriminator_loss=loss.item(),
            real_loss=real_loss.item(),
            fake_loss=fake_loss.item(),
        )
        loss, stats, weight = force_gatherable((loss, stats, batch_size), loss.device)
        return {"loss": loss, "stats": stats, "weight": weight, "optim_idx": 1}

    def inference(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """Return iteration-major codes and a waveform trimmed to input length.

        Input audio has shape (batch, channels, samples). Keyword arguments
        target_bw and target_iter select per-iteration bandwidth and iterations.
        """
        codec = self.encode(x, **kwargs)
        wav = self.decode(codec, target_iter=kwargs.get("target_iter"))
        wav = wav[..., : x.size(-1)]
        return {"wav": wav, "codec": codec}

    def encode(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Encode audio into (streams, batch, frames) integer codes.

        target_bw is applied to each iteration. Save target_iter with the
        codes and pass it again to decode when selecting fewer iterations.
        """
        return self.generator.encode(
            x, target_bw=kwargs.get("target_bw"), target_iter=kwargs.get("target_iter")
        )

    def decode(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Decode (streams, batch, frames) codes, including frame padding.

        Pass the encoding's target_iter; None assumes all configured iterations.
        """
        return self.generator.decode(x, target_iter=kwargs.get("target_iter"))

    def reconstruct(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Reconstruct audio at its original length using the shared encode path.

        target_bw selects bandwidth per iteration; target_iter selects iterations.
        """
        target_bw = kwargs.get("target_bw", None)
        target_iter = kwargs.get("target_iter", None)
        return self.generator.reconstruct(x, target_bw, target_iter)
