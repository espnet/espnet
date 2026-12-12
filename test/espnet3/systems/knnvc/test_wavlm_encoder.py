"""Tests for the WavLM encoder wrapper."""

import inspect
import pickle
from pathlib import Path

import pytest
import torch

from espnet3.systems.knnvc.src.wavlm_encoder import (
    WavLMEncoder,
    _parse_conv_feature_layers,
)

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_paper_layer_is_the_constructor_default | layer 6 is the class default,|
# |                                             | not just a recipe value.     |
# | test_rejects_non_positive_layer             | layer < 1 raises (the index  |
# |                                             | is 1-based).                 |
# | test_rejects_checkpoint_without_cfg_and_model | A foreign checkpoint fails |
# |                                             | with a clear message.        |
# | test_rejects_layer_beyond_checkpoint_depth  | layer > encoder_layers       |
# |                                             | raises before building WavLM.|
# | test_encoder_module_path_is_stable          | The public import path of    |
# |                                             | WavLMEncoder does not move.  |
#
# Building a real WavLMEncoder needs the 1.2 GB WavLM-Large checkpoint, so the
# forward path is covered by the integration script and by
# `scripts/verify_knnvc_port.py` (which compares features against the
# original kNN-VC implementation) rather than here.

# A minimal WavLM config: two transformer layers is enough for the guards
# below, which all fail before any module is constructed.
_TINY_CFG = {"encoder_layers": 2, "encoder_embed_dim": 8}


@pytest.mark.parametrize("layer", [0, -1])
def test_rejects_non_positive_layer(tmp_path, layer):
    with pytest.raises(ValueError, match="1-based"):
        WavLMEncoder(checkpoint=tmp_path / "unused.pt", layer=layer)


def test_rejects_checkpoint_without_cfg_and_model(tmp_path):
    path = tmp_path / "foreign.pt"
    torch.save({"state_dict": {}}, path)

    with pytest.raises(ValueError, match="'cfg' and 'model'"):
        WavLMEncoder(checkpoint=path)


def test_rejects_layer_beyond_checkpoint_depth(tmp_path):
    path = tmp_path / "shallow.pt"
    torch.save({"cfg": _TINY_CFG, "model": {}}, path)

    with pytest.raises(ValueError, match="exceeds encoder_layers"):
        WavLMEncoder(checkpoint=path, layer=6)


def test_encoder_module_path_is_stable():
    """The recipe configs name this class by dotted path; keep it importable."""
    assert WavLMEncoder.__module__ == "espnet3.systems.knnvc.src.wavlm_encoder"
    assert Path(WavLMEncoder.__module__.replace(".", "/") + ".py").name
    assert WavLMEncoder.sample_rate == 16000
    assert WavLMEncoder.hop_length == 320


def test_paper_layer_is_the_constructor_default():
    """``layer=6`` is not merely a recipe value -- it is the class default.

    The released kNN-VC vocoders were trained on WavLM-Large layer 6; a
    different default would silently produce features they cannot vocode.
    """
    params = inspect.signature(WavLMEncoder.__init__).parameters
    assert params["layer"].default == 6


class _Unsafe:
    """A pickled object that restricted loading must refuse."""


def test_encoder_refuses_unsafe_checkpoint_by_default(tmp_path):
    path = tmp_path / "unsafe.pt"
    torch.save({"cfg": _Unsafe(), "model": {}}, path)

    with pytest.raises(pickle.UnpicklingError, match="trust_pickle=True"):
        WavLMEncoder(checkpoint=path)


def test_parse_conv_feature_layers_matches_released_checkpoint():
    spec = "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2"
    layers = _parse_conv_feature_layers(spec)
    assert layers == eval(spec)  # noqa: S307 -- the literal above, as the old code
    assert len(layers) == 7


@pytest.mark.parametrize(
    "spec",
    [
        "__import__('os').system('true')",
        "[(512,10,5)] * n",
        "[(512,10,5)] * 100000",
        "[(512,10,'5')]",
        "[(512,10)]",
        "[]",
        "(512,10,5)",
        "[(512,10,5)",
    ],
)
def test_parse_conv_feature_layers_rejects_anything_else(spec):
    with pytest.raises(ValueError, match="Invalid conv_feature_layers"):
        _parse_conv_feature_layers(spec)


def test_encoder_never_evaluates_a_checkpoint_conv_spec(tmp_path):
    marker = tmp_path / "pwned"
    spec = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
    path = tmp_path / "evil.pt"
    torch.save({"cfg": {"conv_feature_layers": spec}, "model": {}}, path)

    with pytest.raises(ValueError, match="Invalid conv_feature_layers"):
        WavLMEncoder(checkpoint=path)
    assert not marker.exists()
