# Copyright 2025 Jinchuan Tian (Carnegie Mellon University)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Audio I/O implementation for discrete and continuous representations"""

import copy
import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import joblib
import numpy as np
import torch
import torchaudio

from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.abs_io import AbsIO


# NOTE(Jinchuan): derived from egs2/TEMPLATE/asr1/pyscripts/feats/dump_km_label.py
# and convert to a torch.nn.Module.
class KmeansModel(torch.nn.Module):
    """Apply k-means clustering to quantize SSL features into discrete tokens.

    This class loads a pre-trained k-means model and uses it to convert
    continuous SSL features into discrete cluster indices (tokens).
    """

    def __init__(self, km_path: str, device: str = "cpu"):
        """Initialize k-means quantizer from saved model.

        Args:
            km_path: Path to saved k-means model file
            device: Device to place tensors on (default: "cpu")
        """
        super().__init__()
        km_model = joblib.load(km_path)
        C_np = km_model.cluster_centers_.transpose()
        Cnorm_np = (C_np**2).sum(0, keepdims=True)

        self.register_buffer("C", torch.from_numpy(C_np).to(device))
        self.register_buffer("Cnorm", torch.from_numpy(Cnorm_np).to(device))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize features to nearest cluster centers.

        Args:
            x: Feature tensor to quantize

        Returns:
            Tensor of cluster indices (discrete tokens)
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(x)}")

        x = x.to(self.C.device)
        # Compute squared Euclidean distance to all cluster centers
        dist = x.pow(2).sum(-1, keepdim=True) - 2 * torch.matmul(x, self.C) + self.Cnorm
        return dist.argmin(dim=-1, keepdim=True)


class DiscreteAudioIO(AbsIO):
    """Discrete audio I/O using combined codec and SSL tokenizers.

    This class handles audio encoding/decoding using both:
    1. Codec tokens (acoustic/low-level features) from neural audio codecs
    2. SSL tokens (semantic/high-level features) from self-supervised models

    The tokens from both tokenizers are concatenated frame-by-frame to create
    a multi-stream representation where semantic and acoustic information
    are aligned temporally.
    """

    def __init__(
        self,
        # Codec tokenizer parameters
        codec_choice: str = None,
        codec_hf_model_tag: str = None,
        codec_max_token_per_frame: int = 8,
        # SSL tokenizer parameters
        ssl_choice: str = None,
        ssl_hf_model_tag: str = None,
        # General parameters
        stream_weights: List[float] = None,
        delay_interleave: bool = False,
        device: str = "cpu",
    ):
        """Initialize discrete audio I/O handler with combined tokenizers.

        Args:
            codec_choice: Type of codec to use ("ESPnet" or None to disable)
            codec_hf_model_tag: HuggingFace model tag for codec tokenizer
            codec_max_token_per_frame: Maximum number of codec tokens per frame
                (default: 8)
            ssl_choice: Type of SSL model to use ("ESPnet" or None to disable)
            ssl_hf_model_tag: HuggingFace model tag for SSL model
                (e.g., "espnet/xeus")
            stream_weights: Loss weights for each stream. List of weight values,
                one for each stream. Order should be [SSL streams, codec streams].
                If None, all streams get equal weight (1.0).
            delay_interleave: Whether to apply delay interleaving to multi-stream
                tokens (default: False)
            device: Device to run models on (default: "cpu")
        """
        # Initialize parent class (AbsIO which inherits from both ABC and Module)
        super().__init__(modality="audio", is_discrete=True)

        self.codec_choice = codec_choice
        self.codec_hf_model_tag = codec_hf_model_tag
        self.codec_max_token_per_frame = codec_max_token_per_frame

        self.ssl_choice = ssl_choice
        self.ssl_hf_model_tag = ssl_hf_model_tag

        self.stream_weights = stream_weights
        self.delay_interleave = delay_interleave
        self.device = device

        # Determine which tokenizers to use
        self.use_codec = codec_choice is not None
        self.use_ssl = ssl_choice is not None

        if not (self.use_ssl or self.use_codec):
            raise ValueError(
                "At least one tokenizer must be configured. "
                "Provide either codec_choice or ssl_model_path."
            )

        self._init_codec(codec_choice, codec_hf_model_tag, codec_max_token_per_frame)
        self._init_ssl(ssl_choice, ssl_hf_model_tag)
        self._init_sanity_check()

    def _init_codec(
        self,
        codec_choice: str = None,
        codec_hf_model_tag: str = None,
        codec_max_token_per_frame: int = 8,
    ):
        """Initialize codec tokenizer.

        Args:
            codec_choice: Type of codec to use ("ESPnet" or None to disable)
            codec_hf_model_tag: HuggingFace model tag for codec (optional)
            codec_max_token_per_frame: Maximum codec tokens per frame

        Raises:
            NotImplementedError: If codec_choice is not None and not "ESPnet"
        """
        if codec_choice is None:
            # No codec tokenizer
            self.codec_model = None
            self.codec_n_streams = 0
            self.codec_vocab_size = []  # Empty list for no codec
            self.codec_sample_rate = None
            self.codec_frame_shift = None
            self.codec_frame_per_second = None

        elif codec_choice == "ESPnet":
            # Load ESPnet codec model
            if codec_hf_model_tag is not None:
                from espnet3.systems.speechlm.src.codecs import AudioCoding

                model = AudioCoding.from_pretrained(
                    codec_hf_model_tag, device=str(self.device)
                ).model
                self.codec_model = model
            else:
                raise ValueError(
                    "For ESPnet codec, either codec_hf_model_tag must be provided"
                )

            # Extract codec metadata and set attributes
            meta_info = self.codec_model.meta_info()
            self.codec_n_streams = min(
                meta_info["num_streams"], codec_max_token_per_frame
            )
            self.codec_vocab_size = meta_info["code_size_per_stream"][
                : self.codec_n_streams
            ]
            self.codec_sample_rate = meta_info["fs"]
            self.codec_frame_shift = meta_info["frame_shift"]
            self.codec_frame_per_second = (
                self.codec_sample_rate // self.codec_frame_shift
            )

        elif codec_choice == "Xcodec":
            try:
                from transformers import XcodecModel
            except ImportError as e:
                raise ImportError(f"Failed to import 'transformers': {e}")

            # checkpoint for general audio is: hf-audio/xcodec-hubert-general
            self.codec_model = XcodecModel.from_pretrained(codec_hf_model_tag)
            # NOTE(Jinchuan): default SDPA attention may cause slow CuDNN planning.
            # Use flash_attention_3 if available.
            from transformers.utils import is_flash_attn_3_available

            if is_flash_attn_3_available():
                self.codec_model.semantic_model.config._attn_implementation = (
                    "flash_attention_3"
                )
            self.codec_n_streams = min(
                self.codec_model.config.num_quantizers, codec_max_token_per_frame
            )
            self.codec_vocab_size = [
                self.codec_model.config.codebook_size
            ] * self.codec_n_streams
            self.codec_sample_rate = self.codec_model.config.sample_rate
            self.codec_frame_shift = self.codec_model.config.hop_length
            self.codec_frame_per_second = self.codec_model.config.frame_rate
            bandwidth_per_quantizer = (
                math.log2(self.codec_model.config.codebook_size)
                * self.codec_frame_per_second
                / 1000
            )  # kbps
            codec_bandwidth = bandwidth_per_quantizer * self.codec_n_streams

            # Select the closest target bandwidth from available options
            # Xcodec encode requires bandwidth to be in config.target_bandwidths
            target_bandwidths = self.codec_model.config.target_bandwidths
            self.codec_bandwidth = min(
                target_bandwidths, key=lambda x: abs(x - codec_bandwidth)
            )

        else:
            raise NotImplementedError(f"Cannot support codec choice: {codec_choice}")

    def _init_ssl(self, ssl_choice: str = None, ssl_hf_model_tag: str = None):
        """Initialize SSL tokenizer.

        Args:
            ssl_choice: Type of SSL model to use ("ESPnet" or None to disable)
            ssl_hf_model_tag: HuggingFace model tag for SSL model

        Raises:
            NotImplementedError: If ssl_choice is not None and not "ESPnet"
        """
        if ssl_choice is None:
            # No SSL tokenizer
            self.ssl_model = None
            self.km_model = None
            self.ssl_n_streams = 0
            self.ssl_vocab_size = []  # Empty list for consistency with codec
            self.ssl_sample_rate = None
            self.ssl_frame_shift = None
            self.ssl_frame_per_second = None

        elif ssl_choice == "ESPnet":
            if (
                ssl_hf_model_tag != "espnet/xeus"
                and not Path(ssl_hf_model_tag).exists()
            ):
                raise NotImplementedError(
                    f"Currently only support XEUS model ('espnet/xeus'), "
                    f"got '{ssl_hf_model_tag}'"
                )

            # Resolve the published files directly. The legacy model-zoo
            # downloader imports the package that owns this compatibility path.
            ssl_dir = Path(ssl_hf_model_tag)
            if not ssl_dir.exists():
                from huggingface_hub import snapshot_download

                ssl_dir = Path(snapshot_download(ssl_hf_model_tag))
            configs = sorted(ssl_dir.rglob("config.yaml"))
            checkpoints = sorted(ssl_dir.rglob("*.pth"))
            kmeans = sorted(ssl_dir.rglob("*.mdl"))
            ssl_train_config = next(
                (p for p in configs if p.parent.name == "model"), None
            )
            ssl_model_path = next(
                (p for p in checkpoints if "xeus_checkpoint_old" in p.name), None
            )
            ssl_kmeans_path = next((p for p in kmeans if "km_opus_lm" in p.name), None)
            if (
                ssl_train_config is None
                or ssl_model_path is None
                or ssl_kmeans_path is None
            ):
                raise FileNotFoundError(
                    f"{ssl_hf_model_tag} must contain model/config.yaml, "
                    "xeus_checkpoint_old.pth, and km_opus_lm.mdl"
                )

            # Load SSL model
            from espnet3.systems.speechlm.src.ssl import SSLTask

            self.ssl_model, _ = SSLTask.build_model_from_file(
                ssl_train_config,
                ssl_model_path,
                self.device,
            )
            self.ssl_model.eval()

            # Load k-means quantizer with correct device
            self.km_model = KmeansModel(ssl_kmeans_path, device=self.device)

            # Extract SSL metadata
            # NOTE: Cannot parse the metadata from hubert_train_args,
            # using hardcoded values for XEUS
            self.ssl_n_streams = 1
            # SSL uses single vocabulary, stored as list for consistency
            self.ssl_vocab_size = [self.km_model.C.size(1)]
            self.ssl_sample_rate = 16000
            self.ssl_frame_shift = 320
            self.ssl_frame_per_second = self.ssl_sample_rate // self.ssl_frame_shift

        else:
            raise NotImplementedError(f"Cannot support SSL choice: {ssl_choice}")

    def _init_sanity_check(self):
        """Perform sanity checks and set combined values after initialization.

        This method validates that codec and SSL tokenizers are compatible
        when both are used, validates stream weights, and sets up combined
        values for the class.
        """
        # Validate compatibility when both tokenizers are used
        if self.use_codec and self.use_ssl:
            # Check sample rates match
            if self.codec_sample_rate != self.ssl_sample_rate:
                raise ValueError(
                    f"Sample rates must match when using both tokenizers: "
                    f"codec={self.codec_sample_rate} Hz, ssl={self.ssl_sample_rate} Hz"
                )

            # Check frame shift matches
            if self.codec_frame_shift != self.ssl_frame_shift:
                raise ValueError(
                    f"Frame shifts must match when using both tokenizers: "
                    f"codec={self.codec_frame_shift} samples, "
                    f"ssl={self.ssl_frame_shift} samples"
                )

            # Check frames per second matches
            if self.codec_frame_per_second != self.ssl_frame_per_second:
                raise ValueError(
                    f"Frames per second must match when using both tokenizers: "
                    f"codec={self.codec_frame_per_second} fps, "
                    f"ssl={self.ssl_frame_per_second} fps"
                )

            # Set combined values from either tokenizer (they're the same)
            self.sample_rate = self.codec_sample_rate
            self.frame_shift = self.codec_frame_shift
            self.frame_per_second = self.codec_frame_per_second

        elif self.use_codec:
            # Only codec is used
            self.sample_rate = self.codec_sample_rate
            self.frame_shift = self.codec_frame_shift
            self.frame_per_second = self.codec_frame_per_second

        elif self.use_ssl:
            # Only SSL is used
            self.sample_rate = self.ssl_sample_rate
            self.frame_shift = self.ssl_frame_shift
            self.frame_per_second = self.ssl_frame_per_second

        else:
            # This should never happen due to earlier check,
            # but include for completeness
            raise ValueError("At least one tokenizer must be configured")

        # Validate and process stream weights
        total_streams = self.ssl_n_streams + self.codec_n_streams
        if self.stream_weights is None:
            # Default: equal weights for all streams
            self.stream_weights = [1.0] * total_streams
        else:
            # Validate provided weights
            if len(self.stream_weights) != total_streams:
                raise ValueError(
                    f"Number of weights ({len(self.stream_weights)}) must match "
                    f"number of streams ({total_streams}). "
                    f"Expected: {self.ssl_n_streams} SSL + "
                    f"{self.codec_n_streams} codec weights"
                )
            if any(w <= 0 for w in self.stream_weights):
                raise ValueError("All weights must be positive values")
            # Convert to list if it isn't already (in case tuple was passed)
            self.stream_weights = list(self.stream_weights)

        # Pre-compute stream intervals (SSL first, then codec)
        self._stream_intervals = []
        current_offset = 0

        # NOTE(Jinchuan): the first token of each stream is an audio_pad token
        # used in delay interleave
        # Add intervals for SSL streams (first)
        if self.use_ssl:
            for vocab_size in self.ssl_vocab_size:
                self._stream_intervals.append(
                    (current_offset, current_offset + vocab_size + 1)
                )
                current_offset += vocab_size + 1

        # Add intervals for codec streams (after SSL)
        if self.use_codec:
            for vocab_size in self.codec_vocab_size:
                self._stream_intervals.append(
                    (current_offset, current_offset + vocab_size + 1)
                )
                current_offset += vocab_size + 1

        # Build vocabulary list
        self.vocabulary = []

        # Add SSL vocabulary (comes first)
        if self.use_ssl:
            for stream_idx, vocab_size in enumerate(self.ssl_vocab_size):
                self.vocabulary.append(f"<ssl_layer{stream_idx}_pad>")
                for token_id in range(vocab_size):
                    self.vocabulary.append(f"<ssl_layer{stream_idx}_{token_id}>")

        # Add codec vocabulary (comes after SSL)
        if self.use_codec:
            for stream_idx, vocab_size in enumerate(self.codec_vocab_size):
                self.vocabulary.append(f"<codec_layer{stream_idx}_pad>")
                for token_id in range(vocab_size):
                    self.vocabulary.append(f"<codec_layer{stream_idx}_{token_id}>")

        # Add audio padding token
        self.audio_pad = len(self.vocabulary) - 1

    @torch.no_grad()
    def encode_batch(self, data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode a batch of audio data into discrete tokens.

        Args:
            data: Audio tensor of shape [batch, samples, num_channel]
            lengths: Effective sample lengths [batch]

        Returns:
            codes: Encoded tokens [batch, time, n_streams]
        """

        if data.dim() != 3:
            raise ValueError(
                f"Expected 3D tensor [batch, samples, num_channel], got {data.dim()}D"
            )

        data = data.transpose(1, 2)

        # Calculate frame lengths and trim audio to frame boundaries
        frame_lengths = lengths // self.frame_shift
        lengths = frame_lengths * self.frame_shift  # Align to frame boundaries
        data = data[:, :, : max(lengths)]  # Trim to longest actual sample

        # Encode with SSL and/or codec
        ssl_codes = self._ssl_encode_batch(data, lengths) if self.use_ssl else None
        codec_codes = (
            self._codec_encode_batch(data, lengths) if self.use_codec else None
        )

        # Initialize codes tensor with padding tokens for each stream
        batch_size = data.size(0)
        max_frames = max(frame_lengths).item()
        codes = [
            c[0] for c in self._stream_intervals
        ]  # Get padding token for each stream
        codes = torch.Tensor(codes).to(dtype=torch.long, device=data.device)
        codes = codes.tile(
            batch_size, max_frames, 1
        )  # Broadcast to [batch, time, streams]

        def ensure_length(codes, length):
            """Pad or truncate codes to match target length.

            Args:
                codes: Token tensor to adjust
                length: Target sequence length

            Returns:
                Adjusted tensor with exact target length
            """
            cur_length = codes.size(1)
            if cur_length > length:
                codes = codes[:, :length]
            elif cur_length < length:
                diff = length - cur_length
                codes = torch.nn.functional.pad(
                    codes, (0, 0, 0, diff), mode="replicate"
                )
            return codes

        # Fill in SSL codes (first streams)
        if self.use_ssl and ssl_codes is not None:
            codes[:, :, : self.ssl_n_streams] = ensure_length(ssl_codes, max_frames)

        # Fill in codec codes (after SSL streams)
        if self.use_codec and codec_codes is not None:
            codes[:, :, self.ssl_n_streams :] = ensure_length(codec_codes, max_frames)

        # Add vocabulary offsets for each stream to map to global vocabulary
        for stream_idx, (offset_start, _) in enumerate(self._stream_intervals):
            codes[..., stream_idx] = codes[..., stream_idx] + offset_start + 1

        if self.delay_interleave:
            codes = self._apply_delay_interleave(codes)

        return codes

    def decode_batch(
        self, codes: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode a batch of encoded tokens back to audio.

        Note: Only codec tokens are used for audio reconstruction.
        SSL tokens are discarded as they represent semantic information
        that cannot be directly converted back to waveforms.

        Args:
            codes: Encoded tokens [batch, time, n_streams]
            lengths: Frame lengths [batch]

        Returns:
            Tuple of:
                - audio: Reconstructed audio [batch, num_channels, num_samples]
                - audio_lengths: Sample lengths [batch]
        """
        if not self.use_codec:
            raise RuntimeError(
                "Cannot decode audio without codec tokenizer. "
                "SSL tokens alone cannot be converted back to audio."
            )

        # Validate tensor dimensions
        if codes.dim() != 3:
            raise ValueError(
                f"Expected 3D token tensor [batch, time, n_streams], got {codes.dim()}D"
            )

        # Remove delay interleaving if it was applied
        if self.delay_interleave:
            codes = self._apply_delay_deinterleave(codes)
            # Adjust lengths back to original
            lengths = lengths - self.num_stream() + 1

        # Extract only codec tokens (discard SSL tokens)
        codec_codes = codes[..., self.ssl_n_streams :].clone()

        # Remove vocabulary offsets to get original token indices
        for stream_idx in range(self.codec_n_streams):
            global_stream_idx = self.ssl_n_streams + stream_idx
            offset_start, offset_end = self._stream_intervals[global_stream_idx]

            # NOTE(Jinchuan): Maybe need a warning if this triggers?
            codec_codes[..., stream_idx] = torch.clip(
                codec_codes[..., stream_idx],
                min=offset_start + 1,
                max=offset_end - 1,
            )

            codec_codes[..., stream_idx] -= offset_start + 1

        # Decode codec tokens to audio
        audio, audio_lengths = self._codec_decode_batch(codec_codes, lengths)

        return audio, audio_lengths, self.sample_rate

    def _codec_decode_batch(
        self, codes: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode codec tokens back to audio waveforms.

        Args:
            codes: Codec token tensor of shape [batch, time, codec_n_streams]
            lengths: Frame lengths tensor of shape [batch]

        Returns:
            Tuple of:
                - audio: Audio tensor of shape [batch, 1, num_samples]
                - audio_lengths: Sample lengths tensor of shape [batch]
        """
        if self.codec_choice == "ESPnet":
            # Permute from [batch, time, codec_n_streams]
            # to [codec_n_streams, batch, time]
            codes = codes.permute(2, 0, 1)

            # Decode using codec model
            audio = self.codec_model.decode(codes)

            # Ensure output has channel dimension [batch, 1, num_samples]
            if audio.dim() == 2:
                audio = audio.unsqueeze(1)

            # Calculate audio sample lengths from frame lengths
            audio_lengths = lengths * self.frame_shift

        elif self.codec_choice == "Xcodec":
            codes = codes.permute(0, 2, 1)  # [batch, codec_n_streams, time]
            audio = self.codec_model.decode(
                codes
            ).audio_values  # [batch, num_channels, num_samples]
            # Ensure audio has channel dimension [batch, 1, num_samples]
            if audio.dim() == 2:
                audio = audio.unsqueeze(1)

            audio_lengths = lengths * self.frame_shift
        else:
            raise NotImplementedError(
                f"Codec choice '{self.codec_choice}' not implemented for decoding"
            )

        return audio, audio_lengths

    def _ssl_encode_batch(
        self, data: torch.Tensor, length: torch.Tensor
    ) -> torch.Tensor:
        """Encode audio data using SSL tokenizer.

        Args:
            data: Audio tensor of shape [batch, num_channel, num_sample]
            length: Effective sample lengths tensor of shape [batch]

        Returns:
            SSL codes tensor of shape [batch, time, ssl_n_streams]
        """
        if self.ssl_choice == "ESPnet":
            if data.size(1) > 1:
                raise ValueError(
                    "ESPnet-Hubert SSL model doesn't support multi-channel audio"
                )
            feats = self.ssl_model.inference_encode(data.squeeze(1), length)[0]
            ssl_codes = self.km_model(feats)
        else:
            raise NotImplementedError(f"SSL choice '{self.ssl_choice}' not implemented")

        return ssl_codes

    def _codec_encode_batch(
        self, data: torch.Tensor, length: torch.Tensor
    ) -> torch.Tensor:
        """Encode audio data using codec tokenizer.

        Args:
            data: Audio tensor of shape [batch, num_channel, num_sample]
            length: Effective sample lengths tensor of shape [batch]

        Returns:
            Codec codes tensor of shape [batch, time, codec_n_streams]
        """
        if self.codec_choice == "ESPnet":
            if data.size(1) > 1:
                raise ValueError(
                    "ESPnet codec model doesn't support multi-channel audio"
                )

            # Trim audio to actual lengths to avoid encoding padding
            max_len = int(length.max().item())
            data_trimmed = data[:, :, :max_len]

            codes = self.codec_model.encode(data_trimmed)
            # Permute from [codec_n_streams, batch, time]
            # to [batch, time, codec_n_streams]
            codes = codes.permute(1, 2, 0)[:, :, : self.codec_n_streams]
        elif self.codec_choice == "Xcodec":
            max_len = int(length.max().item())
            data_trimmed = data[:, :, :max_len]
            with torch.autocast("cuda", dtype=data_trimmed.dtype):
                codes = self.codec_model.encode(
                    data_trimmed,
                    bandwidth=self.codec_bandwidth,
                    return_dict=False,
                )  # [batch, num_quantizers, time]
            codes = codes.permute(0, 2, 1)[:, :, : self.codec_n_streams]

        else:
            raise NotImplementedError(
                f"Codec choice '{self.codec_choice}' not implemented"
            )

        return codes

    def find_length(self, data: Tuple[np.ndarray, int]) -> int:
        """Calculate frame length after encoding.

        Args:
            data: Tuple of (audio_array, sample_rate) where audio_array
                  has shape [num_channels, num_samples]

        Returns:
            Frame length after encoding (number of frames)
        """
        wav, sr = data
        num_samples = wav.shape[-1] * self.sample_rate / sr
        frame_length = num_samples // self.frame_shift

        if self.delay_interleave:
            frame_length = frame_length + self.num_stream() - 1

        return int(frame_length)

    def preprocess(
        self, data: Tuple[np.ndarray, int]
    ) -> Tuple[np.ndarray, Optional[Tuple[int, np.ndarray]], np.ndarray]:
        """Preprocess audio for discrete tokenization.

        Since tokenization happens on GPU, this returns placeholder sequences
        and passes raw audio as continuous features for on-the-fly encoding.

        Args:
            data: Tuple of (audio_array, sample_rate) where audio_array
                  has shape [num_channels, num_samples]

        Returns:
            Tuple of (seq, conti_feat, loss_mask):
                - seq: Zero-filled placeholder array [length, num_stream]
                - conti_feat: Tuple of (length, transposed_audio) for GPU encoding
                - loss_mask: Stream weights broadcasted to [length, num_stream]
        """
        wav, sr = data

        assert wav.ndim == 2, "Audio array must be 2D: [num_channels, num_samples]"
        wav = wav[:1]  # Use only first channel for tokenization

        # Resample if sample rate doesn't match
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(
                torch.from_numpy(wav), sr, self.sample_rate
            ).numpy()

        length = self.find_length((wav, self.sample_rate))

        ones = np.ones((length, self.num_stream())).astype(np.int32)
        paddings = ones * 0  # Placeholder tokens, actual encoding on GPU
        conti_feat = (length, wav.T)  # Store raw audio for later encoding
        loss_mask = ones * np.array(self.stream_weights).reshape(1, -1)

        return paddings, conti_feat, loss_mask

    def num_stream(self) -> Optional[int]:
        """Get number of parallel streams (SSL + codec).

        Returns:
            Total number of streams combining SSL and codec
        """
        return self.ssl_n_streams + self.codec_n_streams

    def get_vocabulary(self) -> Optional[List[str]]:
        """Get the complete vocabulary list across all streams.

        Returns:
            List of all token symbols for SSL and codec combined
        """
        return self.vocabulary

    def get_stream_interval(self) -> Optional[List[Tuple[int, int]]]:
        """Get vocabulary index ranges for each stream.

        SSL streams come first, followed by codec streams.
        Each tuple represents (start_index, end_index) for that stream.

        Returns:
            List of (start, end) tuples for each stream's vocabulary range
        """
        return self._stream_intervals if self._stream_intervals else None

    def get_stream_weight(self) -> Optional[List[float]]:
        """Get loss weights for each stream.

        Returns:
            List of weight values for each stream.
            Order is [SSL streams, codec streams].
        """
        return self.stream_weights

    def _apply_delay_interleave(self, codes: torch.Tensor) -> torch.Tensor:
        """Apply delay interleaving to multi-stream tokens.

        Each stream is delayed by its index number of frames:
        - Stream 0: no delay
        - Stream 1: delayed by 1 frame
        - Stream 2: delayed by 2 frames, etc.

        Args:
            codes: Token tensor of shape [batch, time, n_streams]

        Returns:
            Interleaved codes of shape [batch, time + n_streams - 1, n_streams]
        """
        B, T, N = codes.size()

        # Initialize output with padding tokens, extended length for delays
        new_codes = [c[0] for c in self._stream_intervals]
        new_codes = torch.Tensor(new_codes).to(dtype=torch.long, device=codes.device)
        new_codes = new_codes.tile(B, T + self.num_stream() - 1, 1)

        # Apply progressive delay to each stream (stream n delayed by n frames)
        for n in range(N):
            new_codes[:, n : n + T, n] = codes[:, :, n]

        return new_codes

    def _apply_delay_deinterleave(self, codes: torch.Tensor) -> torch.Tensor:
        """Remove delay interleaving from multi-stream tokens.

        Inverse operation of _apply_delay_interleave.

        Args:
            codes: Interleaved token tensor of shape [batch, time, n_streams]

        Returns:
            De-interleaved codes of shape [batch, time - n_streams + 1, n_streams]
        """
        _, T, N = codes.size()

        # Calculate original time dimension before delay was added
        T_original = T - self.num_stream() + 1

        # Extract each stream, removing its delay offset
        new_codes = []
        for n in range(N):
            new_codes.append(codes[:, n : n + T_original, n])

        new_codes = torch.stack(new_codes, dim=-1)

        return new_codes

    def copy_for_worker(self) -> "DiscreteAudioIO":
        """Create lightweight copy for multiprocessing workers.

        Keeps preprocessing metadata without loading or copying model weights.

        Returns:
            Lightweight copy suitable for workers
        """
        worker_copy = copy.copy(self)
        worker_copy._modules = self._modules.copy()
        worker_copy.device = "cpu"
        worker_copy.codec_model = None
        worker_copy.ssl_model = None
        worker_copy.km_model = None

        return worker_copy

    def dummy_forward(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        """Perform a dummy forward pass to include parameters in the graph.

        This ensures all encoder parameters participate in the backward pass
        for proper gradient synchronization in distributed training.

        Args:
            ref_tensor: Reference tensor to get device and dtype from

        Returns:
            Output tensor from encode_batch (raw, not summed)
        """
        dummy_samples = self.frame_shift * 20
        dummy_data = torch.zeros(
            1, dummy_samples, 1, device=ref_tensor.device, dtype=ref_tensor.dtype
        )
        dummy_length = torch.tensor(
            [dummy_samples], device=ref_tensor.device, dtype=torch.long
        )
        codes = self.encode_batch(dummy_data, dummy_length)
        return codes


class ContinuousAudioIO(AbsIO):
    """Continuous audio I/O for feature extraction.

    This class handles continuous audio representations using neural encoders
    that produce dense feature vectors instead of discrete tokens.
    """

    def __init__(
        self,
        encoder_choice: str = "huggingface",
        encoder_hf_model_tag: str = "Qwen/Qwen2.5-Omni-7B",
        attn_implementation: str = None,
        dtype: str = "bfloat16",
        device: str = "cpu",
        load_pretrained: bool = True,
    ):
        """Initialize continuous audio encoder.

        Args:
            encoder_choice: Type of encoder ("huggingface")
            encoder_hf_model_tag: HuggingFace model identifier
                (e.g., "Qwen/Qwen2.5-Omni-7B")
            attn_implementation: Attention implementation type
            dtype: Model dtype ("bfloat16", "float16", etc.)
            device: Device for model ("cpu", "cuda", etc.)
            load_pretrained: Load the encoder's pretrained weights. False builds
                it from the config alone, for a caller that is about to load
                a checkpoint carrying them: the omni model these come from is
                then never downloaded (65.68 GiB for Qwen3-Omni-30B-A3B,
                of which the encoder keeps 1.21).
        """
        super().__init__(modality="audio", is_discrete=False)

        self.device = device
        self.encoder_choice = encoder_choice
        self.encoder_hf_model_tag = encoder_hf_model_tag
        self.attn_implementation = attn_implementation
        self.load_pretrained = load_pretrained
        self.dtype_str = dtype

        # Convert string dtype to torch dtype
        self.dtype = getattr(torch, dtype)

        # Initialize the encoder
        self._init_encoder()

    def _init_encoder(self):
        """Initialize the audio encoder model."""
        if self.encoder_choice == "huggingface":
            if self.encoder_hf_model_tag == "Qwen/Qwen2.5-Omni-7B":
                from transformers import (
                    Qwen2_5OmniForConditionalGeneration,
                    Qwen2_5OmniThinkerForConditionalGeneration,
                )

                model_class = Qwen2_5OmniForConditionalGeneration
                thinker_class = Qwen2_5OmniThinkerForConditionalGeneration

            elif self.encoder_hf_model_tag == "Qwen/Qwen3-Omni-30B-A3B-Instruct":
                from transformers import (
                    Qwen3OmniMoeForConditionalGeneration,
                    Qwen3OmniMoeThinkerForConditionalGeneration,
                )

                model_class = Qwen3OmniMoeForConditionalGeneration
                thinker_class = Qwen3OmniMoeThinkerForConditionalGeneration

            else:
                raise NotImplementedError(
                    f"Model {self.encoder_hf_model_tag} not implemented"
                )

            if self.load_pretrained:
                # Load full Qwen multimodal model
                thinker = model_class.from_pretrained(
                    self.encoder_hf_model_tag,
                    attn_implementation=self.attn_implementation,
                    torch_dtype=self.dtype,
                ).thinker
            else:
                thinker = self._thinker_without_weights(thinker_class)

            # Remove unnecessary components, keep only audio tower
            del thinker.model  # Remove language model
            del thinker.visual  # Remove vision components
            del thinker.lm_head  # Remove output head
            self.model = thinker.to(self.device)

            # Load processor for audio preprocessing. AutoFeatureExtractor
            # rather than AutoProcessor: an omni checkpoint's processor also
            # builds the image and video ones, and the video processor
            # imports torchvision, which no espnet extra declares and which
            # this speech-only path never uses. Both read the same
            # `feature_extractor_type` out of preprocessor_config.json -
            # verified equal on Qwen3-Omni-30B-A3B-Instruct: same class,
            # equal to_dict(), bit-identical input_features.
            from transformers import AutoFeatureExtractor

            self.processor = AutoFeatureExtractor.from_pretrained(
                self.encoder_hf_model_tag
            )

            # Set model attributes
            self.d_model = self.model.audio_tower.config.output_dim
            self.sample_rate = self.processor.sampling_rate
            self.hop_length = self.processor.hop_length

        else:
            raise NotImplementedError(
                f"Encoder choice {self.encoder_choice} not implemented"
            )

    def _thinker_without_weights(self, thinker_class):
        """Build the omni model's thinker from its config alone.

        Only the audio tower is kept, and it is 1.8% of the checkpoint
        (1.21 of 65.68 GiB for Qwen3-Omni-30B-A3B), so everything else is
        built on the meta device - no memory, no download beyond the config.
        The tower is built for real, because its sinusoidal position table
        is a non-persistent buffer: no checkpoint carries it, and a meta
        tensor would stay empty.
        """
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self.encoder_hf_model_tag)
        kwargs = dict(attn_implementation=self.attn_implementation, dtype=self.dtype)
        with torch.device("meta"):
            thinker = thinker_class._from_config(config.thinker_config, **kwargs)
        thinker.audio_tower = type(thinker.audio_tower)._from_config(
            config.thinker_config.audio_config, **kwargs
        )
        return thinker

    def preprocess(
        self, data: Tuple[np.ndarray, int]
    ) -> Tuple[np.ndarray, Tuple[int, np.ndarray], np.ndarray]:
        """Preprocess audio for continuous feature extraction.

        Extracts spectrogram features and prepares them for batch encoding.

        Args:
            data: Tuple of (audio_array, sample_rate) where audio_array
                  has shape [num_channels, num_samples]

        Returns:
            Tuple of (seq, conti_feat, loss_mask):
                - seq: Zero array [after_length, 1] as placeholder
                - conti_feat: Tuple of (after_length, mel_features)
                - loss_mask: Zero array [after_length, 1] (no discrete tokens)
        """

        wav, fs = data

        if wav.ndim != 2:
            raise ValueError("Input audio must be 2D array [num_channels, num_samples]")

        if wav.shape[0] > wav.shape[1]:
            wav = wav.T

        # Convert multi-channel to single-channel by taking the first channel
        wav = wav[0]

        # Resample if sample rate is wrong
        if fs != self.sample_rate:
            wav = torchaudio.functional.resample(
                torch.from_numpy(wav), fs, self.sample_rate
            ).numpy()

        # Extract mel-spectrogram features using processor
        output = self.processor(
            [wav],
            truncation=False,
            return_tensors="np",
            do_normalize=True,
            max_length=wav.shape[0],
            return_token_stamps=True,
            return_attention_mask=True,
            sampling_rate=self.sample_rate,
        )

        before_length = wav.shape[0] // self.hop_length
        feat = output["input_features"][0, :, :before_length].T

        # Calculate output length after model's two-layer downsampling
        after_length = self.find_length(None, before_length)

        paddings = np.zeros((after_length, 1)).astype(np.int32)

        return paddings, (after_length, feat), paddings

    def encode_batch(
        self, batch_data: torch.Tensor, length: torch.Tensor
    ) -> List[torch.Tensor]:
        """Encode batch of audio into continuous features.

        Processes audio through the encoder model to extract dense features
        with proper attention masking based on actual audio lengths.

        Args:
            batch_data: Audio tensor [batch, samples, channels]
            length: Frame lengths for each sample [batch]

        Returns:
            List of audio feature tensors, one per sample in batch
        """
        batch_data = batch_data.transpose(1, 2)  # [batch, channels, samples]
        # Create attention mask based on actual lengths
        axis = torch.arange(max(length), dtype=torch.long, device=batch_data.device)
        mask = (axis.unsqueeze(0) < length.unsqueeze(1)).int()

        # Extract audio features using the encoder
        audio_features = self.model.get_audio_features(
            batch_data, feature_attention_mask=mask
        )
        # Qwen encoders can return a tensor or a structured model output.
        if not isinstance(audio_features, torch.Tensor):
            audio_features = audio_features.last_hidden_state
        # Calculate output lengths after model's downsampling
        output_length = self.find_length(None, length)
        audio_features = audio_features.split(output_length.tolist(), dim=0)

        return audio_features

    def find_length(
        self,
        data: Tuple[np.ndarray, int],
        before_length: Union[int, torch.Tensor] = None,
    ) -> Union[int, torch.Tensor]:
        """Calculate frame length after encoding.

        We don't call self.processor as it's very slow to find the length.

        Args:
            data: Tuple of (audio_array, sample_rate) where audio_array
                  has shape [num_channels, num_samples]. Can be None if
                  before_length is provided.
            before_length: Pre-computed frame length before downsampling.
                  If provided, data is ignored. Can be int or torch.Tensor
                  for batch processing.

        Returns:
            Frame length after encoding. Returns int if before_length is int
            or data is provided, returns torch.Tensor if before_length is
            a tensor.
        """
        if before_length is not None:
            frame_length = before_length
        else:
            wav, sr = data
            num_samples = wav.shape[-1] * self.sample_rate / sr
            frame_length = int(num_samples) // self.hop_length

        if self.encoder_hf_model_tag == "Qwen/Qwen2.5-Omni-7B":
            # Apply same downsampling as the encoder model
            frame_length = (frame_length - 1) // 2 + 1  # First layer downsampling
            frame_length = (frame_length - 2) // 2 + 1  # Second layer downsampling

        elif self.encoder_hf_model_tag == "Qwen/Qwen3-Omni-30B-A3B-Instruct":
            # Copied from modeling_qwen3_omni_moe.py L84-87
            input_lengths_leave = frame_length % 100
            feat_lengths = (input_lengths_leave - 1) // 2 + 1
            frame_length = (
                ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (frame_length // 100) * 13
            )

        else:
            raise NotImplementedError(
                f"Model {self.encoder_hf_model_tag} not implemented"
            )

        return frame_length

    def copy_for_worker(self) -> "ContinuousAudioIO":
        """Create lightweight copy for multiprocessing workers.

        For continuous audio, we create a new instance without the model
        since preprocessing doesn't require the encoder model itself.

        Returns:
            Lightweight copy suitable for workers
        """
        worker_copy = copy.copy(self)
        worker_copy._modules = self._modules.copy()
        worker_copy.device = "cpu"
        worker_copy.model = None

        return worker_copy

    def feature_dim(self) -> int:
        """Get feature dimension for continuous representation.

        Returns:
            Feature dimension of encoder output
        """
        return self.d_model

    def dummy_forward(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        """Perform a dummy forward pass to include parameters in the graph.

        This ensures all encoder parameters participate in the backward pass
        for proper gradient synchronization in distributed training.

        Args:
            ref_tensor: Reference tensor to get device and dtype from

        Returns:
            Output tensor from encode_batch (raw, not summed)
        """
        # Get mel dimension from processor (feature_size for Whisper-style)
        n_mels = self.processor.feature_size
        dummy_frames = 4  # Minimal number of frames
        # Input format: [batch, time, n_mels] (spectrogram features)
        dummy_data = torch.zeros(
            1, dummy_frames, n_mels, device=ref_tensor.device, dtype=ref_tensor.dtype
        )
        dummy_length = torch.tensor(
            [dummy_frames], device=ref_tensor.device, dtype=torch.long
        )
        feats = self.encode_batch(dummy_data, dummy_length)
        return feats[0]
