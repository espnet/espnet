#!/usr/bin/env python3
# Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey,
#                                                       Zengwei Yao)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zipformer encoder for ESPnet ASR.

``zipformer.py``, ``subsampling.py`` and ``scaling.py`` next to this file are copied
from icefall (https://github.com/k2-fsa/icefall, ``egs/librispeech/ASR/zipformer``;
Apache-2.0, commit bd32d39), following "Zipformer: A faster and better encoder for
automatic speech recognition" (Yao et al., ICLR 2024). Only the imports, the base
class of ``Zipformer2`` and the removal of the self-tests differ there; see
``scaling.py`` for the pure-PyTorch replacements of ``k2``.

This file adds ``ZipformerEncoder``, the ESPnet ``AbsEncoder`` wrapper. It drives the
``ScheduledFloat`` schedules (``set_batch_count``, from icefall's ``train.py``) itself.
icefall trains with ScaledAdam and the Eden scheduler; here the optimizer and
scheduler are chosen by the recipe.
"""

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import nn
from typeguard import typechecked

from espnet2.asr.encoder.abs_encoder import AbsEncoder
from espnet2.legacy.nets.pytorch_backend.nets_utils import make_pad_mask
from espnet3.systems.esp2_asr.src.models.zipformer.subsampling import Conv2dSubsampling
from espnet3.systems.esp2_asr.src.models.zipformer.zipformer import Zipformer2


def set_batch_count(model: nn.Module, batch_count: float) -> None:
    """Set ``batch_count`` of every ``ScheduledFloat`` (as icefall does)."""
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = batch_count
        if hasattr(module, "name"):
            module.name = name


class ZipformerEncoder(AbsEncoder):
    """Zipformer encoder for ESPnet ASR models.

    Wraps icefall's ``Conv2dSubsampling`` front-end and ``Zipformer2`` encoder.
    Features of shape (batch, frames, ``input_size``) are subsampled by 2 by the
    front-end and by a further ``output_downsampling_factor`` (2) by the encoder,
    i.e. 4x in total (25 Hz for 10 ms features).

    In training, the ``ScheduledFloat`` schedules of the encoder (dropout rates,
    skip rates, balancer / whitening probabilities, ...) follow a batch counter that
    this module keeps (one count per training forward call, stored in the
    ``batch_idx_train`` buffer so it survives checkpointing). icefall measures it as
    ``batch_idx_train * max_duration * world_size / ref_duration`` with
    ``ref_duration = 600`` seconds, so ``batch_count_scale`` should be
    ``(seconds of audio per batch per GPU) * world_size / 600`` for the schedules to
    advance as they do in icefall (1.0 counts plain batches).

    Args:
        input_size: Feature dimension (>= 7; inputs need >= 9 frames).
        output_downsampling_factor: Output downsampling; leave at 2.
        downsampling_factor: Frame-rate reduction of each stack.
        encoder_dim: Embedding dimension of each stack (int or tuple).
        num_encoder_layers: Layers per stack.
        encoder_unmasked_dim: Channels never masked in training.
        query_head_dim: Query/key dimension per head.
        pos_head_dim: Positional-score dimension per head.
        value_head_dim: Value dimension per head.
        num_heads: Attention heads per stack.
        feedforward_dim: Feed-forward width per stack.
        cnn_module_kernel: Depthwise kernel size per stack.
        pos_dim: Relative positional-encoding dimension.
        dropout_rate: Dropout rate; ``None`` uses icefall's schedule 0.3 -> 0.1 over
            the first 20000 (scaled) batches.
        warmup_batches: Warm-up length controlling the layer dropout.
        causal: Use chunkwise causal convolution (see icefall).
        chunk_size: Chunk sizes for causal training; -1 means no chunking.
        left_context_frames: Left-context frames for causal training.
        batch_count_scale: See above.
    """

    @typechecked
    def __init__(
        self,
        input_size: int,
        output_downsampling_factor: int = 2,
        downsampling_factor: Sequence[int] = (1, 2, 4, 8, 4, 2),
        encoder_dim: Union[int, Sequence[int]] = (192, 256, 384, 512, 384, 256),
        num_encoder_layers: Union[int, Sequence[int]] = (2, 2, 3, 4, 3, 2),
        encoder_unmasked_dim: Union[int, Sequence[int]] = 192,
        query_head_dim: Union[int, Sequence[int]] = 32,
        pos_head_dim: Union[int, Sequence[int]] = 4,
        value_head_dim: Union[int, Sequence[int]] = 12,
        num_heads: Union[int, Sequence[int]] = (4, 4, 4, 8, 4, 4),
        feedforward_dim: Union[int, Sequence[int]] = (
            512,
            768,
            1024,
            1536,
            1024,
            768,
        ),
        cnn_module_kernel: Union[int, Sequence[int]] = (31, 31, 15, 15, 15, 31),
        pos_dim: int = 48,
        dropout_rate: Optional[float] = None,
        warmup_batches: float = 4000.0,
        causal: bool = False,
        chunk_size: Sequence[int] = (-1,),
        left_context_frames: Sequence[int] = (-1,),
        batch_count_scale: float = 1.0,
    ):
        """Initialize the encoder."""
        super().__init__()
        if input_size < 7:
            raise ValueError(f"input_size must be >= 7, got {input_size}")

        def _as_tuple(value):
            return tuple(value) if not isinstance(value, int) else value

        self.encoder = Zipformer2(
            output_downsampling_factor=output_downsampling_factor,
            downsampling_factor=tuple(downsampling_factor),
            encoder_dim=_as_tuple(encoder_dim),
            num_encoder_layers=_as_tuple(num_encoder_layers),
            encoder_unmasked_dim=_as_tuple(encoder_unmasked_dim),
            query_head_dim=_as_tuple(query_head_dim),
            pos_head_dim=_as_tuple(pos_head_dim),
            value_head_dim=_as_tuple(value_head_dim),
            num_heads=_as_tuple(num_heads),
            feedforward_dim=_as_tuple(feedforward_dim),
            cnn_module_kernel=_as_tuple(cnn_module_kernel),
            pos_dim=pos_dim,
            dropout=dropout_rate,
            warmup_batches=warmup_batches,
            causal=causal,
            chunk_size=list(chunk_size),
            left_context_frames=list(left_context_frames),
        )
        self._output_size = max(self.encoder.encoder_dim)
        self.encoder_embed = Conv2dSubsampling(
            in_channels=input_size, out_channels=self.encoder.encoder_dim[0]
        )
        self.batch_count_scale = batch_count_scale
        self.register_buffer("batch_idx_train", torch.zeros((), dtype=torch.long))
        self._batch_count = None
        self.register_load_state_dict_post_hook(self._reset_batch_count)

    @staticmethod
    def _reset_batch_count(module, incompatible_keys) -> None:
        module._batch_count = None

    def _update_schedules(self) -> None:
        """Advance the batch counter and refresh every ``ScheduledFloat``."""
        if self._batch_count is None:
            self._batch_count = int(self.batch_idx_train)
            # After a resume, restore the values an unbroken run holds here: the
            # ones set at the last multiple of 10.
            last = self._batch_count - self._batch_count % 10
            set_batch_count(self, last * self.batch_count_scale)
        if self._batch_count % 10 == 0:
            set_batch_count(self, self._batch_count * self.batch_count_scale)
        self._batch_count += 1
        self.batch_idx_train += 1

    def output_size(self) -> int:
        """Return the output dimension."""
        return self._output_size

    def forward(
        self,
        xs_pad: torch.Tensor,
        ilens: torch.Tensor,
        prev_states: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode padded features.

        Args:
            xs_pad: Padded features (B, T, input_size).
            ilens: Valid frames of each utterance (B,).
            prev_states: Unused (streaming is not supported by this wrapper).

        Returns:
            Output (B, T', output_size) with T' = ceil(((T - 7) // 2) / 2), the
            output lengths (B,), and None.
        """
        if xs_pad.size(1) < 9:
            raise ValueError(
                f"Zipformer needs at least 9 input frames, got {xs_pad.size(1)}"
            )
        if self.training:
            self._update_schedules()
        x, x_lens = self.encoder_embed(xs_pad, ilens)
        pad_mask = make_pad_mask(x_lens, maxlen=x.size(1)).to(x.device)
        x, x_lens = self.encoder(x.transpose(0, 1), x_lens, pad_mask)
        return x.transpose(0, 1), x_lens, None
