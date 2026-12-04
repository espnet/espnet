"""Native XEUS loading for SpeechLM's discrete audio tokenizer."""

import argparse
from pathlib import Path
from typing import Optional, Union

import torch
import yaml

from espnet3.systems.speechlm.src.utils.safe_torch_load import safe_torch_load
from espnet3.systems.speechlm.src.vendor.asr.encoder.e_branchformer_encoder import (
    EBranchformerEncoder,
)
from espnet3.systems.speechlm.src.vendor.asr.encoder.transformer_encoder import (
    TransformerEncoder,
)
from espnet3.systems.speechlm.src.vendor.asr.frontend.cnn import CNNFrontend
from espnet3.systems.speechlm.src.vendor.asr.frontend.default import DefaultFrontend
from espnet3.systems.speechlm.src.vendor.asr.preencoder.linear import LinearProjection
from espnet3.systems.speechlm.src.vendor.asr.preencoder.sinc import LightweightSincConvs
from espnet3.systems.speechlm.src.vendor.asr.specaug.specaug import SpecAug
from espnet3.systems.speechlm.src.vendor.layers.global_mvn import GlobalMVN
from espnet3.systems.speechlm.src.vendor.layers.utterance_mvn import UtteranceMVN
from espnet3.systems.speechlm.src.vendor.ssl.espnet_model import ESPnetSSLModel
from espnet3.systems.speechlm.src.vendor.ssl.loss.hubert import HuBERTLoss
from espnet3.systems.speechlm.src.vendor.ssl.utils.mask import Masking

_FRONTENDS = {"wav2vec_cnn": CNNFrontend, "default": DefaultFrontend}
_ENCODERS = {"transformer": TransformerEncoder, "e_branchformer": EBranchformerEncoder}
_PREENCODERS = {"linear": LinearProjection, "sinc": LightweightSincConvs}
_NORMALIZERS = {"global_mvn": GlobalMVN, "utterance_mvn": UtteranceMVN}


def _build_model(args: argparse.Namespace) -> ESPnetSSLModel:
    token_list = (
        args.token_list
        if isinstance(args.token_list, (list, tuple))
        else Path(args.token_list).read_text().splitlines()
    )
    if args.input_size is None:
        frontend = _FRONTENDS[args.frontend](**args.frontend_conf)
        input_size = frontend.output_size()
    else:
        frontend = None
        input_size = args.input_size
    specaug = SpecAug(**args.specaug_conf) if getattr(args, "specaug", None) else None
    normalize = (
        _NORMALIZERS[args.normalize](**args.normalize_conf)
        if getattr(args, "normalize", None)
        else None
    )
    preencoder = None
    if getattr(args, "preencoder", None):
        conf = dict(args.preencoder_conf)
        conf.setdefault("input_size", input_size)
        preencoder = _PREENCODERS[args.preencoder](**conf)
        input_size = preencoder.output_size()
    encoder = _ENCODERS[args.encoder](input_size=input_size, **args.encoder_conf)
    losses = []
    for entry in args.loss:
        losses.append(
            HuBERTLoss(
                encoder_output_size=encoder.output_size(), **entry.get("conf", {})
            )
        )
    util_attributes = (
        set().union(*(loss.util_attributes for loss in losses)) if losses else set()
    )
    required_inputs = (
        set().union(*(loss.required_inputs for loss in losses)) if losses else set()
    )
    util_modules = torch.nn.ModuleDict()
    if "mask" in util_attributes:
        mask_conf = next(
            (x.get("conf", {}) for x in args.util if x["name"] == "mask"), {}
        )
        util_modules["mask"] = Masking(
            encoder_embed_dim=encoder.output_size(), **mask_conf
        )
    return ESPnetSSLModel(
        frontend=frontend,
        specaug=specaug,
        normalize=normalize,
        preencoder=preencoder,
        encoder=encoder,
        token_list=list(token_list),
        losses=losses,
        util_attributes=util_attributes,
        required_inputs=required_inputs,
        util_modules=util_modules,
    )


class SSLTask:
    """Build a native ESPnet SSL model from its archived config and weights."""

    @staticmethod
    def build_model_from_file(
        config_file: Optional[Union[str, Path]],
        model_file: Union[str, Path],
        device: str = "cpu",
    ):
        if config_file is None:
            config_file = Path(model_file).parent / "config.yaml"
        with Path(config_file).open(encoding="utf-8") as stream:
            args = argparse.Namespace(**yaml.safe_load(stream))
        model = _build_model(args)
        state = safe_torch_load(model_file, map_location="cpu")
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("module", state))
        model.load_state_dict(state, strict=True)
        return model.to(device).eval(), args
