"""Offline coverage for the native SpeechLM Xcodec path."""

from types import SimpleNamespace

import pytest
import torch

from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.audio import (
    DiscreteAudioIO,
)


class _FakeXcodec(torch.nn.Module):
    config = SimpleNamespace(
        num_quantizers=2,
        codebook_size=8,
        sample_rate=16000,
        hop_length=320,
        frame_rate=50,
        target_bandwidths=[0.8, 1.6],
    )

    @classmethod
    def from_pretrained(cls, tag):
        assert tag == "test/xcodec"
        return cls()

    def encode(self, audio, bandwidth, return_dict):
        assert audio.shape == (2, 1, 640)
        assert bandwidth == 0.8
        assert return_dict is False
        return torch.zeros(2, 2, 2, dtype=torch.long)

    def decode(self, codes):
        assert codes.shape == (2, 2, 2)
        return SimpleNamespace(audio_values=torch.zeros(2, 640))


def _make_io(monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "XcodecModel", _FakeXcodec, raising=False)
    monkeypatch.setattr(
        transformers.utils, "is_flash_attn_3_available", lambda: False
    )
    return DiscreteAudioIO(codec_choice="Xcodec", codec_hf_model_tag="test/xcodec")


def test_xcodec_constructor_encode_decode(monkeypatch):
    io = _make_io(monkeypatch)
    assert io.num_stream() == 2
    assert io.get_stream_weight() == [1.0, 1.0]

    audio = torch.zeros(2, 640, 1)
    lengths = torch.tensor([640, 640])
    codes = io.encode_batch(audio, lengths)
    assert codes.shape == (2, 2, 2)
    reconstructed, output_lengths, sample_rate = io.decode_batch(codes, lengths // 320)
    assert reconstructed.shape == (2, 1, 640)
    assert output_lengths.tolist() == [640, 640]
    assert sample_rate == 16000


def test_unsupported_legacy_and_empty_choices(monkeypatch):
    with pytest.raises(NotImplementedError, match="only codec_choice='Xcodec'"):
        DiscreteAudioIO(codec_choice="ESPnet")
    with pytest.raises(NotImplementedError, match="does not provide an SSL"):
        DiscreteAudioIO(codec_choice="Xcodec", ssl_choice="ESPnet")
    with pytest.raises(ValueError, match="At least one tokenizer"):
        DiscreteAudioIO(codec_choice=None)
