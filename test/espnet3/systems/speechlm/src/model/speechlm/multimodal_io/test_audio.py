"""Unit tests for `espnet3.systems.speechlm.src.model.speechlm.multimodal_io.audio`."""

import contextlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.audio import (
    ContinuousAudioIO,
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

    def __init__(self):
        super().__init__()
        self.semantic_model = torch.nn.Dropout(0.1)

    @classmethod
    def from_pretrained(cls, tag):
        assert tag == "test/xcodec"
        return cls()

    def encode(self, audio, bandwidth, return_dict):
        assert bandwidth == 0.8
        assert return_dict is False
        n_frames = audio.shape[-1] // 320
        return torch.zeros(audio.shape[0], 2, n_frames, dtype=torch.long)

    def decode(self, codes):
        n_samples = codes.shape[-1] * 320
        return SimpleNamespace(audio_values=torch.zeros(codes.shape[0], n_samples))


def _make_xcodec_io(monkeypatch, **kwargs):
    pytest.importorskip("transformers")
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(XcodecModel=_FakeXcodec)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.utils",
        SimpleNamespace(is_flash_attn_3_available=lambda: False),
    )
    return DiscreteAudioIO(
        codec_choice="Xcodec", codec_hf_model_tag="test/xcodec", **kwargs
    )


def test_xcodec_constructor_encode_decode_and_delay(monkeypatch):
    """Encode, decode, vocab, intervals, preprocess, and delay interleave for Xcodec."""
    io = _make_xcodec_io(monkeypatch, delay_interleave=True)
    assert io.num_stream() == 2
    assert io.get_stream_weight() == [1.0, 1.0]
    vocab = io.get_vocabulary()
    assert len(vocab) == 2 * (1 + 8)
    assert vocab[0] == "<codec_layer0_pad>"
    assert vocab[9] == "<codec_layer1_pad>"
    assert io.get_stream_interval() == [(0, 9), (9, 18)]

    wav = np.zeros((1, 16000), dtype=np.float32)
    assert io.find_length((wav, 16000)) == 50 + 1  # 50 frames + (2 - 1) delay
    assert io.find_length((np.zeros((1, 48000), dtype=np.float32), 48000)) == 51
    seq, conti_feat, loss_mask = io.preprocess((wav, 16000))
    assert seq.shape == (51, 2)
    assert conti_feat[0] == 51
    assert loss_mask.shape == (51, 2)

    audio = torch.zeros(2, 640, 1)
    lengths = torch.tensor([640, 640])
    codes = io.encode_batch(audio, lengths)
    assert codes.shape == (2, 3, 2)  # 2 frames + 1 delay
    reconstructed, output_lengths, sample_rate = io.decode_batch(
        codes, torch.tensor([3, 3])
    )
    assert reconstructed.shape == (2, 1, 640)
    assert output_lengths.tolist() == [640, 640]
    assert sample_rate == 16000

    # Roundtrip delay interleave/deinterleave
    raw_codes = torch.randint(0, 8, (2, 10, 2))
    interleaved = io._apply_delay_interleave(raw_codes)
    assert interleaved.shape == (2, 11, 2)
    torch.testing.assert_close(io._apply_delay_deinterleave(interleaved), raw_codes)

    # Worker copy drops model parameters while keeping preprocessing identical
    with patch.object(DiscreteAudioIO, "_init_codec", side_effect=AssertionError):
        worker = io.copy_for_worker()
    assert not list(worker.parameters())
    assert worker.get_vocabulary() == io.get_vocabulary()
    w_seq, w_conti, w_mask = worker.preprocess((wav, 16000))
    np.testing.assert_array_equal(w_seq, seq)
    np.testing.assert_array_equal(w_mask, loss_mask)
    assert w_conti[0] == conti_feat[0]

    # dummy_forward returns encoded codes tensor
    dummy = io.dummy_forward(torch.zeros(1))
    assert dummy.shape == (1, 21, 2)


def test_unsupported_legacy_and_empty_choices():
    """Reject removed codec and SSL choices and an empty tokenizer setup."""
    with pytest.raises(NotImplementedError, match="only codec_choice='Xcodec'"):
        DiscreteAudioIO(codec_choice="ESPnet")
    with pytest.raises(NotImplementedError, match="does not provide an SSL"):
        DiscreteAudioIO(codec_choice="Xcodec", ssl_choice="ESPnet")
    with pytest.raises(ValueError, match="At least one tokenizer"):
        DiscreteAudioIO(codec_choice=None)


@pytest.mark.parametrize(
    "bad_weights",
    [[float("nan"), 1.0], [float("inf"), 1.0], [-1.0, 1.0], [0.0, 1.0], [1.0]],
)
def test_stream_weights_rejects_invalid(monkeypatch, bad_weights):
    """Reject NaN, Inf, zero, negative, or mismatched stream weights."""
    with pytest.raises(ValueError):
        _make_xcodec_io(monkeypatch, stream_weights=bad_weights)


def test_discrete_audio_io_stays_in_eval_mode(monkeypatch):
    """DiscreteAudioIO and its codec submodules stay in eval mode under train()."""
    io = _make_xcodec_io(monkeypatch)
    assert not io.training
    assert not io.codec_model.training
    assert not io.codec_model.semantic_model.training

    parent = torch.nn.Module()
    parent.io = io
    parent.train(True)

    assert not io.training
    assert not io.codec_model.training
    assert not io.codec_model.semantic_model.training

    with pytest.raises(ValueError, match="boolean"):
        io.train("yes")


# --- ContinuousAudioIO ---

_THINKERS = {
    "Qwen/Qwen2.5-Omni-7B": "Qwen2_5OmniThinkerForConditionalGeneration",
    "Qwen/Qwen3-Omni-30B-A3B-Instruct": "Qwen3OmniMoeThinkerForConditionalGeneration",
}
_OMNI_MODELS = {
    "Qwen/Qwen2.5-Omni-7B": "Qwen2_5OmniForConditionalGeneration",
    "Qwen/Qwen3-Omni-30B-A3B-Instruct": "Qwen3OmniMoeForConditionalGeneration",
}


def _tiny_thinker_config(model_tag):
    audio = dict(
        d_model=16,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        output_dim=8,
        num_mel_bins=16,
        max_source_positions=50,
        n_window=5,
    )
    text = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
    )
    vision = dict(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16
    )
    if model_tag == "Qwen/Qwen2.5-Omni-7B":
        from transformers.models.qwen2_5_omni import configuration_qwen2_5_omni as c

        return c.Qwen2_5OmniThinkerConfig(
            audio_config=audio,
            text_config=text,
            vision_config={**vision, "fullatt_block_indexes": [0]},
        )
    from transformers.models.qwen3_omni_moe import configuration_qwen3_omni_moe as c

    return c.Qwen3OmniMoeThinkerConfig(
        audio_config={**audio, "downsample_hidden_size": 8},
        text_config={
            **text,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 8,
            "head_dim": 8,
        },
        vision_config={**vision, "deepstack_visual_indexes": [0]},
    )


def _hub_stubs(thinker_config):
    stack = contextlib.ExitStack()
    stack.enter_context(
        patch(
            "transformers.AutoConfig.from_pretrained",
            return_value=types.SimpleNamespace(thinker_config=thinker_config),
        )
    )
    stack.enter_context(
        patch(
            "transformers.AutoFeatureExtractor.from_pretrained",
            return_value=types.SimpleNamespace(sampling_rate=16000, hop_length=160),
        )
    )
    return stack


class TestContinuousAudioIO:
    def _make_continuous_io(self, model_tag="Qwen/Qwen2.5-Omni-7B"):
        with patch.object(ContinuousAudioIO, "_init_encoder"):
            io = ContinuousAudioIO(
                encoder_choice="huggingface",
                encoder_hf_model_tag=model_tag,
            )
        io.d_model = 3584
        io.sample_rate = 16000
        io.hop_length = 160
        io.n_samples = 480000
        return io

    def test_init_worker_copy_and_find_length(self):
        io = self._make_continuous_io()
        assert io.modality == "audio"
        assert io.is_discrete is False
        assert io.feature_dim() == 3584
        assert io.find_length(None, before_length=100) == 25
        lengths = torch.tensor([100, 200, 50])
        torch.testing.assert_close(
            io.find_length(None, before_length=lengths),
            torch.tensor([25, 50, 12]),
        )
        assert io.find_length((np.zeros((1, 48000)), 48000)) == 25
        assert io.find_length((np.zeros((1, 16000)), 16000)) == 25

        io.model = torch.nn.Linear(2, 2)
        with patch.object(
            ContinuousAudioIO, "_init_encoder", side_effect=AssertionError
        ):
            worker = io.copy_for_worker()
        assert not list(worker.parameters())
        assert worker.feature_dim() == io.feature_dim()

        bad_io = self._make_continuous_io("unknown/model")
        with pytest.raises(NotImplementedError):
            bad_io.find_length(None, before_length=100)

    @pytest.mark.parametrize(
        "model_tag", ["Qwen/Qwen2.5-Omni-7B", "Qwen/Qwen3-Omni-30B-A3B-Instruct"]
    )
    @pytest.mark.parametrize("structured_output", [False, True])
    def test_encode_batch_extracts_features(self, model_tag, structured_output):
        io = self._make_continuous_io(model_tag)
        lengths = torch.tensor([100, 50])
        output_lengths = io.find_length(None, before_length=lengths)
        features = torch.arange(int(output_lengths.sum()) * 4).reshape(-1, 4)
        batch = torch.randn(2, 100, 80)

        class _Encoder(torch.nn.Module):
            def get_audio_features(self, data, feature_attention_mask):
                torch.testing.assert_close(data, batch.transpose(1, 2))
                expected = torch.arange(100).unsqueeze(0) < lengths.unsqueeze(1)
                torch.testing.assert_close(feature_attention_mask, expected.int())
                return (
                    types.SimpleNamespace(last_hidden_state=features)
                    if structured_output
                    else features
                )

        io.model = _Encoder()
        result = io.encode_batch(batch, lengths)
        assert [value.shape[0] for value in result] == output_lengths.tolist()
        torch.testing.assert_close(torch.cat(result), features)

    @pytest.mark.parametrize(
        "model_tag", ["Qwen/Qwen2.5-Omni-7B", "Qwen/Qwen3-Omni-30B-A3B-Instruct"]
    )
    def test_without_weights_builds_what_checkpoint_fills(self, model_tag):
        transformers = pytest.importorskip("transformers")
        config = _tiny_thinker_config(model_tag)
        thinker_class = getattr(transformers, _THINKERS[model_tag])
        model_class = getattr(transformers, _OMNI_MODELS[model_tag])

        # The keys that released checkpoints use, whichever module holds the tower
        reference = type(
            ContinuousAudioIO._audio_tower_owner(
                thinker_class._from_config(config)
            ).audio_tower
        )._from_config(config.audio_config)

        with (
            _hub_stubs(config),
            patch.object(
                model_class, "from_pretrained", side_effect=AssertionError("fetched")
            ),
        ):
            io = ContinuousAudioIO(
                encoder_hf_model_tag=model_tag, dtype="float32", load_pretrained=False
            )

        built = io.model.state_dict()
        assert {k: v.shape for k, v in built.items()} == {
            f"audio_tower.{k}": v.shape for k, v in reference.state_dict().items()
        }
        assert not any(t.is_meta for t in io.model.parameters())
        assert not any(t.is_meta for t in io.model.buffers())
        assert io.d_model == config.audio_config.output_dim

    @pytest.mark.parametrize(
        "model_tag", ["Qwen/Qwen2.5-Omni-7B", "Qwen/Qwen3-Omni-30B-A3B-Instruct"]
    )
    def test_encode_batch_with_the_transformers_encoder(self, model_tag):
        """The real audio tower gives find_length frames and ignores padding."""
        pytest.importorskip("transformers")
        config = _tiny_thinker_config(model_tag)
        config.audio_config.n_window = 50
        config.audio_config.n_window_infer = 100
        with _hub_stubs(config):
            io = ContinuousAudioIO(
                encoder_hf_model_tag=model_tag, dtype="float32", load_pretrained=False
            ).eval()
        batch = torch.randn(2, 100, config.audio_config.num_mel_bins)
        lengths = torch.tensor([100, 60])
        with torch.no_grad():
            features = io.encode_batch(batch, lengths)
            alone = io.encode_batch(batch[1:, :60], lengths[1:])
        assert [tuple(value.shape) for value in features] == [
            (int(length), io.feature_dim()) for length in io.find_length(None, lengths)
        ]
        torch.testing.assert_close(features[1], alone[0], atol=1e-5, rtol=1e-4)

    def test_with_weights_loads_omni_model_and_preprocess(self):
        transformers = pytest.importorskip("transformers")
        model_tag = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        config = _tiny_thinker_config(model_tag)
        thinker = getattr(transformers, _THINKERS[model_tag])._from_config(config)
        audio_tower = ContinuousAudioIO._audio_tower_owner(thinker).audio_tower
        model_class = getattr(transformers, _OMNI_MODELS[model_tag])

        with (
            _hub_stubs(config),
            patch.object(
                model_class,
                "from_pretrained",
                return_value=types.SimpleNamespace(thinker=thinker),
            ) as fetched,
        ):
            io = ContinuousAudioIO(encoder_hf_model_tag=model_tag, dtype="float32")
        fetched.assert_called_once()
        assert io.model.audio_tower is audio_tower
        assert [name for name, _ in io.model.named_children()] == ["audio_tower"]

        T, feat_dim = 16000, 80
        before_length = T // io.hop_length
        after_length = io.find_length(None, before_length=before_length)
        io.processor = MagicMock(
            return_value={
                "input_features": np.zeros((1, feat_dim, T), dtype=np.float32)
            }
        )
        seq, conti_feat, loss_mask = io.preprocess(
            (np.zeros((T, 1), dtype=np.float32), io.sample_rate)
        )
        assert seq.shape == (after_length, 1)
        assert conti_feat[0] == after_length
        assert conti_feat[1].shape == (before_length, feat_dim)
        assert loss_mask.shape == (after_length, 1)
