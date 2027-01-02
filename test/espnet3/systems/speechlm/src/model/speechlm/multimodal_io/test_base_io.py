"""Unit tests for SpeechLM multimodal `BaseIO` contract."""

import pytest
import torch

from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.base_io import BaseIO


class _DummyDiscreteIO(BaseIO):
    def __init__(self):
        super().__init__(modality="text", is_discrete=True)

    def preprocess(self, data):
        return data

    def encode_batch(self, data, lengths):
        return data

    def decode_batch(self, codes, lengths):
        return codes


def test_base_io_contract_and_defaults():
    io = _DummyDiscreteIO()
    assert io.modality == "text"
    assert io.is_discrete is True

    for method, args in [
        ("find_length", ("abc",)),
        ("copy_for_worker", ()),
        ("feature_dim", ()),
        ("num_stream", ()),
        ("get_vocabulary", ()),
        ("get_stream_interval", ()),
        ("get_stream_weight", ()),
        ("dummy_forward", (torch.zeros(1),)),
    ]:
        with pytest.raises(NotImplementedError):
            getattr(io, method)(*args)
