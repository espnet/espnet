"""Unit tests for `espnet3.systems.speechlm.src.model.speechlm.multimodal_io.text`."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.text import (
    HuggingFaceTextIO,
)


class _MockTokenizer:
    def encode(self, text, **kwargs):
        return list(range(min(len(text.split()) + 2, 50)))

    def decode(self, token_ids, **kwargs):
        return " ".join(f"w{i}" for i in token_ids)

    def get_vocab(self):
        return {f"tok_{i}": i for i in range(80)}


class _MockConfig:
    vocab_size = 100


@pytest.fixture
def text_io():
    mod = "espnet3.systems.speechlm.src.model.speechlm.multimodal_io.text"
    with (
        patch(f"{mod}.AutoTokenizer") as mock_at,
        patch(f"{mod}.AutoConfig") as mock_ac,
    ):
        mock_at.from_pretrained.return_value = _MockTokenizer()
        mock_ac.from_pretrained.return_value = _MockConfig()
        io = HuggingFaceTextIO(tokenizer_name="mock-tokenizer")
    return io


class TestHuggingFaceTextIO:
    def test_init_vocab_intervals_weights_and_copy(self, text_io):
        assert text_io.modality == "text"
        assert text_io.is_discrete is True
        assert text_io.vocab_size == 100
        assert text_io.num_stream() == 1
        vocab = text_io.get_vocabulary()
        assert len(vocab) == 100
        assert vocab[-1] == "<unused_99>"
        assert text_io.get_stream_interval() == [(0, 100)]
        assert text_io.get_stream_weight() == [1.0]

        mod = "espnet3.systems.speechlm.src.model.speechlm.multimodal_io.text"
        with (
            patch(f"{mod}.AutoTokenizer") as mock_at,
            patch(f"{mod}.AutoConfig") as mock_ac,
        ):
            mock_at.from_pretrained.return_value = _MockTokenizer()
            mock_ac.from_pretrained.return_value = _MockConfig()
            copy = text_io.copy_for_worker()
        assert isinstance(copy, HuggingFaceTextIO)
        assert copy is not text_io

    def test_preprocess_find_length_and_decode_batch(self, text_io):
        text = "hello world test"
        length = text_io.find_length(text)
        seq, conti_feat, loss_mask = text_io.preprocess(text)
        assert seq.shape == (length, 1)
        assert seq.dtype == np.int32
        assert conti_feat is None
        assert loss_mask.shape == seq.shape
        assert np.all(loss_mask == 1.0)

        tokens_1stream = torch.tensor([[[1], [2], [3]], [[4], [5], [0]]])
        lengths = torch.tensor([3, 2])
        result = text_io.decode_batch(tokens_1stream, lengths)
        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], str)
