"""Transducer model assembled from ESPnet2 modules and pluggable losses."""

import functools
from typing import Callable, Dict, List, Optional, Union

import torch
from torch.amp import autocast

from espnet2.torch_utils.device_funcs import force_gatherable
from espnet2.train.abs_espnet_model import AbsESPnetModel
from espnet3.systems.transducer.src.losses.base import BaseTransducerLoss, LossInput


def read_token_list(token_list: Union[str, List[str]]) -> List[str]:
    """Read the tokens from a file if a path is given.

    Args:
        token_list: Tokens, or the path of a file with one token per line.

    Returns:
        The tokens.

    Examples:
        >>> read_token_list(["<blank>", "a"])
        ['<blank>', 'a']

    """
    if isinstance(token_list, str):
        with open(token_list, encoding="utf-8") as f:
            return [line.rstrip() for line in f]
    return list(token_list)


class TransducerModel(AbsESPnetModel):
    """Encoder, prediction network and joint network trained with any losses.

    Blank is token ID 0. Sizes are derived here, so the encoder, decoder and
    joint network are given as factories (``_partial_: true`` in YAML).

    Args:
        token_list: Tokens, or the path of a file with one token per line.
        encoder: Called with ``input_size``.
        decoder: Prediction network, called with ``vocab_size``.
        joint_network: Called with ``output_size``, ``encoder_size`` and
            ``decoder_size``.
        losses: Losses by name. The name appears in the logs as
            ``loss_<name>``. At most one may need extra joint outputs.
        frontend: Waveform to features.
        specaug: Feature augmentation, applied in training only.
        normalize: Feature normalization.

    Raises:
        ValueError: If there is no loss, or more than one needs extra outputs.

    """

    def __init__(
        self,
        token_list: Union[str, List[str]],
        encoder: Callable[..., torch.nn.Module],
        decoder: Callable[..., torch.nn.Module],
        joint_network: Callable[..., torch.nn.Module],
        losses: Dict[str, BaseTransducerLoss],
        frontend: Optional[torch.nn.Module] = None,
        specaug: Optional[torch.nn.Module] = None,
        normalize: Optional[torch.nn.Module] = None,
    ):
        """Build the modules."""
        super().__init__()
        if not losses:
            raise ValueError("At least one loss is required")
        extended = [name for name, loss in losses.items() if loss.extra_outputs]
        if len(extended) > 1:
            raise ValueError(f"Only one loss may extend the joint output: {extended}")

        self.token_list = read_token_list(token_list)
        self.vocab_size = len(self.token_list)
        self.frontend = frontend
        self.specaug = specaug
        self.normalize = normalize

        input_size = frontend.output_size() if frontend is not None else 1
        self.encoder = encoder(input_size=input_size)
        self.decoder = decoder(vocab_size=self.vocab_size)
        # The loss that defines the extra joint outputs, if there is one.
        self.joint_loss_name = extended[0] if extended else None
        extra = losses[extended[0]].extra_outputs if extended else 0
        self.joint_network = joint_network(
            output_size=self.vocab_size + extra,
            encoder_size=self.encoder.output_size,
            decoder_size=self.decoder.output_size,
        )
        for loss in losses.values():
            loss.build(
                self.encoder.output_size, self.decoder.output_size, self.vocab_size
            )
        self.losses = torch.nn.ModuleDict(losses)

    def encode(self, speech: torch.Tensor, speech_lengths: torch.Tensor):
        """Encode a batch of waveforms.

        Args:
            speech: (B, S)
            speech_lengths: (B,)

        Returns:
            Encoder outputs (B, T, D_enc) and their lengths (B,).

        """
        with autocast("cuda", enabled=False):
            feats, lengths = self._extract_feats(speech, speech_lengths)
            if self.specaug is not None and self.training:
                feats, lengths = self.specaug(feats, lengths)
            if self.normalize is not None:
                feats, lengths = self.normalize(feats, lengths)
        return self.encoder(feats, lengths)

    def _extract_feats(self, speech, speech_lengths):
        speech = speech[:, : speech_lengths.max()]
        if self.frontend is None:
            return speech.unsqueeze(-1) if speech.dim() == 2 else speech, speech_lengths
        return self.frontend(speech, speech_lengths)

    def forward(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        **kwargs,
    ):
        """Compute the weighted sum of the losses.

        Args:
            speech: (B, S)
            speech_lengths: (B,)
            text: Label IDs padded with -1. (B, U)
            text_lengths: (B,)
            kwargs: Ignored.

        Returns:
            The loss, a dict with ``loss`` and ``loss_<name>``, and the batch
            size.

        """
        encoder_out, encoder_out_lens = self.encode(speech, speech_lengths)
        targets = text[:, : int(text_lengths.max())]
        targets = targets.masked_fill(targets < 0, 0).long()

        @functools.lru_cache(maxsize=None)
        def run_decoder() -> torch.Tensor:
            self.decoder.set_device(encoder_out.device)
            blank = targets.new_zeros(targets.size(0), 1)
            return self.decoder(torch.cat([blank, targets], dim=1))

        inputs = LossInput(
            encoder_out=encoder_out,
            encoder_out_lens=encoder_out_lens.long(),
            targets=targets,
            target_lens=text_lengths.long(),
            vocab_size=self.vocab_size,
            compute_decoder_out=run_decoder,
            joint_network=self.joint_network,
        )
        total, stats = 0.0, {}
        for name, loss_module in self.losses.items():
            value = loss_module(inputs)
            total = total + loss_module.weight * value
            stats[f"loss_{name}"] = value.detach()
        stats["loss"] = total.detach()
        return force_gatherable((total, stats, speech.size(0)), total.device)

    def collect_feats(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Extract the features used by the ``collect_stats`` stage.

        Args:
            speech: (B, S)
            speech_lengths: (B,)
            kwargs: Ignored.

        Returns:
            ``feats`` (B, T, D_feat) and ``feats_lengths`` (B,).

        """
        feats, lengths = self._extract_feats(speech, speech_lengths)
        return {"feats": feats, "feats_lengths": lengths}
