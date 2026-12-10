"""PhoneticXeus backend model for the phone recognition system."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from espnet2.asr.ctc import CTC
from espnet2.asr.encoder.e_branchformer_encoder import EBranchformerEncoder
from espnet2.asr.frontend.cnn import CNNFrontend
from espnet2.asr.preencoder.linear import LinearProjection
from espnet2.legacy.nets.pytorch_backend.nets_utils import make_pad_mask
from espnet2.torch_utils.safe_torch_load import safe_torch_load


def _load_vocab(model_id: str, revision: str | None = None) -> List[str]:
    """Fetch the IPA token list that belongs to a checkpoint.

    Taken from the same repository as the weights, so the vocabulary can never
    drift out of step with the CTC output layer it labels.

    Args:
        model_id: Hugging Face repository holding ``ipa_vocab.json``.
        revision: Git revision to pin the download to, so a later update to
            ``model_id`` cannot change the vocabulary a published score was
            measured against.

    Returns:
        Tokens ordered by id, so index ``i`` is the label of CTC output ``i``.
    """
    path = hf_hub_download(model_id, "ipa_vocab.json", revision=revision)
    token_to_id = json.loads(Path(path).read_text(encoding="utf-8"))
    tokens = [""] * len(token_to_id)
    for token, index in token_to_id.items():
        tokens[int(index)] = token
    return tokens


class PhoneticXeus(torch.nn.Module):
    """Run the published PhoneticXeus model over raw waveforms.

    Instantiated by the ``infer`` stage from ``conf/inference.yaml``, which
    passes ``device``. Call it with one utterance's waveform and it returns the
    greedy CTC transcript.

    Args:
        model_id: Hugging Face repository holding ``phoneticxeus_state_dict.pt``.
        frontend_conf: CNN frontend configuration.
        preencoder_output_size: Preencoder output dimension.
        encoder_conf: E-Branchformer encoder configuration.
        interctc_layer_idx: Encoder layers used for intermediate CTC.
        interctc_use_conditioning: Whether intermediate CTC conditions the encoder.
        ctc_conf: CTC configuration.
        device: Torch device string, injected by the inference provider.
        revision: Git revision to pin both downloads to, so a later update to
            ``model_id`` cannot change the vocabulary or weights a published
            score was measured against.

    Raises:
        RuntimeError: If the checkpoint does not fit the rebuilt architecture,
            or if the encoder would not apply the intermediate CTC feedback.

    The model configuration is provided by ``egs3/TEMPLATE/pr/conf/inference.yaml``.
    """

    def __init__(
        self,
        model_id: str,
        frontend_conf: dict,
        preencoder_output_size: int,
        encoder_conf: dict,
        interctc_layer_idx: list[int],
        interctc_use_conditioning: bool,
        ctc_conf: dict,
        device: str,
        revision: str | None = None,
    ) -> None:
        """Load the published vocabulary and weights and build the model.

        Args:
            model_id: Hugging Face repository holding the vocabulary and
                checkpoint.
            frontend_conf: CNN frontend configuration.
            preencoder_output_size: Preencoder output dimension.
            encoder_conf: E-Branchformer encoder configuration.
            interctc_layer_idx: Encoder layers used for intermediate CTC.
            interctc_use_conditioning: Whether intermediate CTC conditions the encoder.
            ctc_conf: CTC configuration.
            device: Torch device string, injected by the inference provider.
            revision: Git revision to pin both downloads to.
        """
        super().__init__()
        self.token_list = _load_vocab(model_id, revision=revision)
        self.blank_id = self.token_list.index("<blank>")

        self.frontend = CNNFrontend(**frontend_conf)
        self.preencoder = LinearProjection(
            input_size=self.frontend.output_size(),
            output_size=preencoder_output_size,
        )
        self.encoder = EBranchformerEncoder(
            input_size=preencoder_output_size,
            interctc_layer_idx=list(interctc_layer_idx),
            interctc_use_conditioning=interctc_use_conditioning,
            **encoder_conf,
        )
        self.ctc = CTC(
            odim=len(self.token_list),
            encoder_output_size=encoder_conf["output_size"],
            **ctc_conf,
        )
        # Built here rather than by the encoder, matching how the published
        # model attaches it, so the checkpoint's weights have a home.
        self.encoder.conditioning_layer = torch.nn.Linear(
            len(self.token_list), encoder_conf["output_size"]
        )

        self._load_weights(model_id, revision=revision)

        self.device = torch.device(device)
        self.to(self.device).eval()

    def _load_weights(self, model_id: str, revision: str | None = None) -> None:
        """Load the published weights and refuse a partial match.

        Args:
            model_id: Hugging Face repository id.
            revision: Git revision to pin the download to.

        Raises:
            RuntimeError: If any parameter is missing or unexpected. The
                upstream loader tolerates both, which is how a silently
                half-loaded model goes unnoticed.
        """
        checkpoint = hf_hub_download(
            model_id, "phoneticxeus_state_dict.pt", revision=revision
        )
        state_dict = safe_torch_load(checkpoint, map_location="cpu")
        if "state_dict" in state_dict:
            state_dict = {
                key.replace("net.", ""): value
                for key, value in state_dict["state_dict"].items()
                if key.startswith("net.")
            }
        info = self.load_state_dict(state_dict, strict=False)
        if info.missing_keys or info.unexpected_keys:
            raise RuntimeError(
                f"{model_id} does not match the rebuilt architecture. "
                f"Missing: {sorted(info.missing_keys)[:5]}. "
                f"Unexpected: {sorted(info.unexpected_keys)[:5]}."
            )

    def encode(self, speech: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Run the frontend, preencoder and encoder over one batch.

        Args:
            speech: Waveforms, shape ``(batch, samples)``.
            lengths: Sample counts per utterance, shape ``(batch,)``.

        Returns:
            Encoder output, shape ``(batch, frames, 1024)``.
        """
        feats, feats_lengths = self.frontend(speech, lengths)
        feats, feats_lengths = self.preencoder(feats, feats_lengths)
        # `ctc` is required for the feedback: the encoder calls `ctc.softmax`
        # on each intermediate output before adding it back into the stream.
        encoder_out, _, _ = self.encoder(
            feats,
            feats_lengths,
            masks=make_pad_mask(feats_lengths).to(feats.device),
            ctc=self.ctc,
        )
        if isinstance(encoder_out, tuple):
            # With interctc layers the encoder also returns the intermediates.
            encoder_out = encoder_out[0]
        return encoder_out

    @torch.no_grad()
    def forward(self, speech: np.ndarray | torch.Tensor) -> Dict[str, str]:
        """Transcribe one utterance into IPA phones.

        Args:
            speech: A 16 kHz mono waveform, shape ``(samples,)``.

        Returns:
            ``{"hyp": <concatenated IPA>, "tokens": <slash-separated phones>}``.
            ``hyp`` drops the special tokens and is what the metrics score;
            ``tokens`` keeps the model's own phone boundaries for inspection.
        """
        if not isinstance(speech, torch.Tensor):
            speech = torch.from_numpy(np.asarray(speech, dtype=np.float32))
        speech = speech.to(device=self.device, dtype=torch.float32)
        if speech.dim() == 1:
            speech = speech.unsqueeze(0)
        lengths = torch.full(
            (speech.size(0),), speech.size(1), dtype=torch.long, device=self.device
        )

        logits = self.ctc.ctc_lo(self.encode(speech, lengths))
        ids = logits.argmax(dim=-1)[0]
        # Standard CTC collapse: drop repeats, then drop blanks.
        keep = torch.ones_like(ids, dtype=torch.bool)
        keep[1:] = ids[1:] != ids[:-1]
        keep &= ids != self.blank_id
        tokens = [self.token_list[i] for i in ids[keep].tolist()]
        phones = [t for t in tokens if not (t.startswith("<") and t.endswith(">"))]
        return {"hyp": "".join(phones).strip(), "tokens": "/".join(tokens)}
