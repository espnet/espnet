"""Tests for native SpeechLM codec and SSL checkpoint loading."""

from pathlib import Path

import pytest
import torch
import yaml

from espnet3.systems.speechlm.src import codecs
from espnet3.systems.speechlm.src import ssl as ssl_loader
from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.audio import (
    DiscreteAudioIO,
)


class TinyCodec(torch.nn.Module):
    def __init__(self, value: float = 0.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))
        self.fs = 16000
        self.num_streams = 1
        self.frame_shift = 320
        self.code_size_per_stream = [8]

    def meta_info(self):
        return {
            "fs": self.fs,
            "num_streams": self.num_streams,
            "frame_shift": self.frame_shift,
            "code_size_per_stream": self.code_size_per_stream,
        }

    def encode(self, x, **kwargs):
        return x[..., :1].round().long()

    def decode(self, x, **kwargs):
        return x.float()


def test_codec_loader_uses_named_files_and_strict_state(tmp_path, monkeypatch):
    monkeypatch.setitem(codecs._CODEC_CLASSES, "soundstream", TinyCodec)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text("codec: soundstream\ncodec_conf: {}\n")
    torch.save({"module": {"weight": torch.tensor(3.0)}}, model_dir / "model.pt")
    # An unrelated checkpoint must not be selected before model.pt.
    torch.save({"bad": torch.tensor(1.0)}, model_dir / "unrelated.pt")

    loaded = codecs.AudioCoding.from_pretrained(str(tmp_path))
    assert torch.equal(loaded.codec.weight, torch.tensor(3.0))
    assert loaded.fs == 16000


def test_codec_loader_rejects_unexpected_checkpoint_keys(tmp_path, monkeypatch):
    monkeypatch.setitem(codecs._CODEC_CLASSES, "soundstream", TinyCodec)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text("codec: soundstream\ncodec_conf: {}\n")
    torch.save(
        {"weight": torch.tensor(3.0), "unexpected": torch.tensor(1.0)},
        model_dir / "model.pt",
    )
    with pytest.raises(RuntimeError, match="does not match"):
        codecs.AudioCoding.from_pretrained(str(tmp_path))


def test_ssl_loader_requires_complete_native_bundle(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text("encoder: e_branchformer\n")
    with pytest.raises(FileNotFoundError, match="xeus_checkpoint_old"):
        DiscreteAudioIO(ssl_choice="ESPnet", ssl_hf_model_tag=str(tmp_path))


def test_ssl_loader_does_not_import_model_zoo(monkeypatch, tmp_path):
    monkeypatch.setattr(ssl_loader, "_build_model", lambda args: None)
    config = tmp_path / "config.yaml"
    weights = tmp_path / "xeus_checkpoint_old.pth"
    config.write_text(yaml.safe_dump({}))
    torch.save({}, weights)
    with pytest.raises((AttributeError, RuntimeError, KeyError)):
        ssl_loader.SSLTask.build_model_from_file(config, weights)
