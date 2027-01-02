"""Tests for the transducer system's tokenizer step and feature statistics."""

from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf

from espnet3.systems.transducer.src.model import TransducerModel
from espnet3.systems.transducer.system import TransducerSystem


def _train(tokenizer):
    """Run the train stage with the tokenizer and the training itself replaced."""
    system = TransducerSystem.__new__(TransducerSystem)
    system.training_config = OmegaConf.create(
        {"tokenizer": tokenizer, "dataset_dir": "unused"}
    )
    # Only the model trainer is replaced, so that the parent stage's own
    # tokenizer check runs too.
    with mock.patch("espnet3.systems.base.system.BaseSystem.train") as train:
        with mock.patch.object(TransducerSystem, "_save_model_config"):
            with mock.patch.object(TransducerSystem, "train_tokenizer") as build:
                system.train()
    train.assert_called_once()
    return build


def test_train_builds_missing_tokenizer(tmp_path):
    """A configured tokenizer that is missing is built first."""
    config = {"save_path": str(tmp_path), "model_type": "bpe"}
    assert _train(config).called


def test_train_keeps_an_existing_tokenizer(tmp_path):
    """A tokenizer whose files exist is not built again."""
    for suffix in ("model", "vocab"):
        (tmp_path / f"char.{suffix}").write_text("", encoding="utf-8")
    config = {"save_path": str(tmp_path), "model_type": "char"}
    assert not _train(config).called


def test_train_rejects_arguments():
    """The stage takes no arguments."""
    system = TransducerSystem.__new__(TransducerSystem)
    with pytest.raises(TypeError):
        system.train("unexpected")


def test_collect_feats_passes_waveforms_without_a_frontend():
    """Without a frontend the features are the cut waveforms."""
    model = TransducerModel.__new__(TransducerModel)
    torch.nn.Module.__init__(model)
    model.frontend = None
    speech = torch.arange(10.0).reshape(2, 5)
    out = model.collect_feats(speech=speech, speech_lengths=torch.tensor([4, 3]))
    assert out["feats"].shape == (2, 4, 1)
    assert out["feats_lengths"].tolist() == [4, 3]
