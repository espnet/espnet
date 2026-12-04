"""Native codec loading for SpeechLM.

The SpeechLM engine owns this small inference adapter so codec loading does not
need the ESPnet2 task registry.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import yaml

from espnet3.systems.speechlm.src.utils.safe_torch_load import safe_torch_load
from espnet3.systems.speechlm.src.vendor.gan_codec.dac.dac import DAC
from espnet3.systems.speechlm.src.vendor.gan_codec.encodec.encodec import Encodec
from espnet3.systems.speechlm.src.vendor.gan_codec.funcodec.funcodec import FunCodec
from espnet3.systems.speechlm.src.vendor.gan_codec.soundstream.soundstream import (
    SoundStream,
)

_CODEC_CLASSES = {
    "soundstream": SoundStream,
    "encodec": Encodec,
    "dac": DAC,
    "funcodec": FunCodec,
}


class _CodecModel(torch.nn.Module):
    def __init__(self, codec: torch.nn.Module):
        super().__init__()
        self.codec = codec

    def meta_info(self) -> Dict[str, Any]:
        return self.codec.meta_info()

    def encode(self, audio: torch.Tensor, **kwargs):
        if audio.ndim == 1:
            audio = audio[None, None]
        elif audio.ndim == 2:
            audio = audio[:, None]
        return self.codec.encode(audio, **kwargs)

    def decode(self, codes: torch.Tensor, **kwargs):
        return self.codec.decode(codes, **kwargs)


class AudioCoding:
    """Load and run an ESPnet GAN codec without ESPnet2 imports."""

    def __init__(
        self,
        train_config: Union[str, Path],
        model_file: Union[str, Path],
        dtype: str = "float32",
        device: Union[str, torch.device] = "cpu",
        **kwargs,
    ):
        with Path(train_config).open(encoding="utf-8") as stream:
            args = argparse.Namespace(**yaml.safe_load(stream))
        codec_name = getattr(args, "codec", "soundstream")
        codec_conf = getattr(args, "codec_conf", {}) or {}
        codec_class = _CODEC_CLASSES.get(codec_name)
        if codec_class is None:
            raise ValueError(f"Unsupported codec {codec_name!r}")
        codec = codec_class(**codec_conf)
        state = safe_torch_load(model_file, map_location="cpu")
        if isinstance(state, dict):
            for key in ("state_dict", "module", "model", "codec"):
                value = state.get(key)
                if isinstance(value, dict):
                    state = value
                    break
            state = {
                key.removeprefix("module.")
                .removeprefix("model.")
                .removeprefix("codec."): value
                for key, value in state.items()
            }
        missing, unexpected = codec.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Codec checkpoint does not match {codec_name}: "
                f"missing={missing}, unexpected={unexpected}"
            )
        self.model = (
            _CodecModel(codec).to(device=device, dtype=getattr(torch, dtype)).eval()
        )
        self.codec = self.model.codec
        self.device = device
        self.decode_conf = (
            {"target_bw": kwargs.get("target_bandwidth")}
            if isinstance(codec, (SoundStream, DAC))
            else {}
        )

    @staticmethod
    def from_pretrained(model_tag: Optional[str] = None, **kwargs):
        if model_tag is None:
            return AudioCoding(**kwargs)
        path = Path(model_tag)
        if not path.exists():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(model_tag))
        configs = sorted(path.rglob("config.yaml"))
        models = sorted(path.rglob("*.pth")) + sorted(path.rglob("*.pt"))
        model_file = next(
            (p for p in models if p.name in {"model.pth", "model.pt", "model.pth.tar"}),
            None,
        )
        if model_file is None and models:
            model_file = models[0]
        config_file = next((p for p in configs if p.parent.name == "model"), None)
        if config_file is None and configs:
            config_file = configs[0]
        if config_file is None or model_file is None:
            raise FileNotFoundError(f"No codec config/checkpoint found in {path}")
        kwargs.update(train_config=str(config_file), model_file=str(model_file))
        return AudioCoding(**kwargs)

    def __call__(self, audio, decode_conf=None, encode_only=False):
        audio = torch.as_tensor(audio, device=self.device)
        codes = self.model.encode(audio, **(decode_conf or self.decode_conf))
        result = {"codes": codes}
        if not encode_only:
            result["resyn_audio"] = self.model.decode(codes)
        return result

    def decode(self, codes):
        return {
            "resyn_audio": self.model.decode(torch.as_tensor(codes, device=self.device))
        }

    @property
    def fs(self):
        return getattr(self.codec, "fs", None)
