"""Tests for the ESC-50 system, whose packed config does not need BEATs."""

import pytest
import torch
import yaml

from egs3.esc50.esp2_cls.src.system import (  # noqa: E402
    ESC50System,
    embed_beats_config,
    read_beats_config,
)
from espnet3.systems.esp2_cls.system import ESP2CLSSystem


def _write_config(path, beats_config=None):
    """Write a minimal training config.yaml with a BEATs encoder."""
    encoder_conf = {"beats_ckpt_path": "/some/BEATs_iter3.pt", "fbank_mean": 1.0}
    if beats_config is not None:
        encoder_conf["beats_config"] = beats_config
    path.write_text(yaml.safe_dump({"encoder": "beats", "encoder_conf": encoder_conf}))


def test_read_beats_config(tmp_path):
    """The architecture comes out of the checkpoint's cfg."""
    ckpt = tmp_path / "beats.pt"
    torch.save({"cfg": {"deep_norm": True, "encoder_layers": 12}}, ckpt)
    assert read_beats_config(ckpt) == {"deep_norm": True, "encoder_layers": 12}


def test_embed_beats_config_clears_the_checkpoint(tmp_path):
    """The cfg is copied in and beats_ckpt_path is cleared."""
    path = tmp_path / "config.yaml"
    _write_config(path)
    embed_beats_config(path, {"deep_norm": True, "dropout_input": 0.1})
    encoder_conf = yaml.safe_load(path.read_text())["encoder_conf"]
    assert encoder_conf["beats_ckpt_path"] is None
    assert encoder_conf["beats_config"] == {"deep_norm": True, "dropout_input": 0.1}
    assert encoder_conf["fbank_mean"] == 1.0


def test_embed_beats_config_keeps_training_overrides(tmp_path):
    """What the run overrode wins over the checkpoint, as in the encoder."""
    path = tmp_path / "config.yaml"
    _write_config(path, {"encoder_layerdrop": 0.1})
    embed_beats_config(path, {"encoder_layerdrop": 0.05, "deep_norm": True})
    merged = yaml.safe_load(path.read_text())["encoder_conf"]["beats_config"]
    assert merged == {"encoder_layerdrop": 0.1, "deep_norm": True}


def test_embed_beats_config_needs_an_encoder(tmp_path):
    """A config without encoder_conf is reported, not silently left alone."""
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"encoder": "beats"}))
    with pytest.raises(KeyError):
        embed_beats_config(path, {})


def test_system_keeps_the_cls_stages():
    """Only pack_model differs from the shared classification system."""
    assert ESC50System.stages == ESP2CLSSystem.stages
    assert ESC50System.pack_model is not ESP2CLSSystem.pack_model
