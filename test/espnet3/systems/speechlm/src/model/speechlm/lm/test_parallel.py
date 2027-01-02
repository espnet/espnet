"""Unit tests for `espnet3.systems.speechlm.src.model.speechlm.lm.parallel`."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from espnet3.systems.speechlm.src.model.speechlm.lm.loss import (
    memory_efficient_load_balancing_loss,
)
from espnet3.systems.speechlm.src.model.speechlm.lm.parallel import (
    build_parallel_hf_class,
    configure_moe_model,
)
from espnet3.systems.speechlm.src.model.speechlm.multimodal_io.base_io import BaseIO


class _MockConfig:
    architectures = ["MockModel"]
    vocab_size = 100
    hidden_size = 64
    _attn_implementation = "flash_attention_2"


class _MockInnerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

    def forward(self, inputs_embeds=None, position_ids=None, **kwargs):
        class _Out:
            pass

        out = _Out()
        out.last_hidden_state = inputs_embeds
        out.past_key_values = None
        out.router_logits = None
        out.get = lambda key, default=None: default
        return out


class _MockHFModel(nn.Module):
    config_class = _MockConfig

    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = _MockConfig()
        self.config = config
        self.model = _MockInnerModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(_MockConfig())


class _FakeLigerFn:
    calls = []

    @staticmethod
    def apply(*args):
        _FakeLigerFn.calls.append(args)
        return (
            torch.zeros((), requires_grad=True),
            torch.zeros(()),
            torch.zeros(()),
        )


@pytest.fixture
def patch_mock_hf(monkeypatch):
    """Patch transformers + Liger kernel strictly for tests using MockModel."""
    import transformers

    from espnet3.systems.speechlm.src.model.speechlm.lm import (
        parallel as parallel_module,
    )

    monkeypatch.setattr(parallel_module, "transformers", transformers)
    monkeypatch.setattr(transformers, "MockModel", _MockHFModel, raising=False)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _MockConfig()),
    )
    monkeypatch.setattr(
        "espnet3.systems.speechlm.src.model.speechlm.lm.loss."
        "LigerFusedLinearCrossEntropyFunction",
        _FakeLigerFn,
    )
    _FakeLigerFn.calls.clear()


class _MockDiscreteIO(BaseIO):
    def __init__(self, vocab_size=100, n_stream=1, modality="text"):
        super().__init__(modality=modality, is_discrete=True)
        self._vocab_size = vocab_size
        self._n_stream = n_stream

    def num_stream(self):
        return self._n_stream

    def get_vocabulary(self):
        return [f"{self.modality}_tok_{i}" for i in range(self._vocab_size)]

    def get_stream_interval(self):
        per_stream = self._vocab_size // self._n_stream
        return [(i * per_stream, (i + 1) * per_stream) for i in range(self._n_stream)]

    def get_stream_weight(self):
        return [1.0] * self._n_stream

    def preprocess(self, data):
        return (
            np.zeros((3, self._n_stream), dtype=np.int64),
            None,
            np.ones((3, self._n_stream), dtype=np.float32),
        )

    def find_length(self, data):
        return 3

    def copy_for_worker(self):
        return self

    def feature_dim(self):
        return None

    def encode_batch(self, feats, lengths):
        return torch.zeros(feats.shape[0], 3, self._n_stream, dtype=torch.long)

    def decode_batch(self, codes, lengths):
        return [None] * codes.shape[0]

    def dummy_forward(self, ref_tensor=None):
        return torch.zeros(1, requires_grad=True)


class _MockContinuousIO(BaseIO):
    def __init__(self, feat_dim=80):
        super().__init__(modality="audio", is_discrete=False)
        self._feat_dim = feat_dim
        self.proj = nn.Linear(feat_dim, feat_dim)

    def num_stream(self):
        return None

    def get_vocabulary(self):
        return None

    def get_stream_interval(self):
        return None

    def feature_dim(self):
        return self._feat_dim

    def encode_batch(self, feats, lengths):
        return feats

    def decode_batch(self, codes, lengths):
        return [None] * codes.shape[0]

    def copy_for_worker(self):
        return self

    def dummy_forward(self, ref_tensor=None):
        return torch.zeros(1, self._feat_dim, requires_grad=True)


def _make_vocab_meta(text_io, audio_io=None):
    vocab = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|eot|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|text|>",
        "<|audio|>",
        "<|image|>",
        "<|video|>",
        "<|toolcall|>",
    ]
    while len(vocab) < 256:
        vocab.append(f"<|unused_{len(vocab)}|>")

    intervals = {"special_token": [(0, 256)]}
    text_start = 256
    vocab.extend(text_io.get_vocabulary())
    intervals["text"] = [
        (text_start + s, text_start + e) for s, e in text_io.get_stream_interval()
    ]
    text_end = len(vocab)

    if audio_io is not None:
        mm_start = len(vocab)
        vocab.extend(audio_io.get_vocabulary())
        intervals["discrete_audio"] = [
            (mm_start + s, mm_start + e) for s, e in audio_io.get_stream_interval()
        ]
        mm_end = len(vocab)
        num_stream = max(text_io.num_stream(), audio_io.num_stream())
    else:
        mm_start = None
        mm_end = None
        num_stream = text_io.num_stream()

    vocab_size = len(vocab)
    return {
        "vocab": vocab,
        "vocab_intervals": intervals,
        "vocab_weight": torch.ones(vocab_size, dtype=torch.float32),
        "vocab_size": vocab_size,
        "mm_start": mm_start,
        "mm_end": mm_end,
        "text_start": text_start,
        "text_end": text_end,
        "num_stream": num_stream,
    }


@pytest.fixture
def model_components():
    text_io = _MockDiscreteIO(vocab_size=100, n_stream=1, modality="text")
    audio_io = _MockDiscreteIO(vocab_size=400, n_stream=4, modality="audio")
    multimodal_io = nn.ModuleDict({"text": text_io, "discrete_audio": audio_io})
    vocab_meta = _make_vocab_meta(text_io, audio_io)
    return multimodal_io, vocab_meta


@pytest.fixture
def parallel_model(patch_mock_hf, model_components):
    multimodal_io, vocab_meta = model_components
    cls = build_parallel_hf_class("mock-model")
    return cls.from_pretrained(
        "mock-model",
        multimodal_io=multimodal_io,
        vocab_meta=vocab_meta,
    )


class TestBuildAndFromPretrained:
    def test_returns_subclass_and_rebuilds_embeddings(
        self, parallel_model, model_components
    ):
        _, vocab_meta = model_components
        assert isinstance(parallel_model, _MockHFModel)
        assert (
            parallel_model.model.embed_tokens.weight.shape[0]
            == vocab_meta["vocab_size"]
        )
        assert parallel_model.lm_head.weight.shape[0] == vocab_meta["vocab_size"]
        assert parallel_model.stream_emb.weight.shape == (
            parallel_model.num_stream,
            parallel_model.config.hidden_size,
        )
        assert parallel_model.multimodal_vocab_range == (
            vocab_meta["mm_start"],
            vocab_meta["mm_end"],
        )
        assert parallel_model.vocab_weight.shape == (vocab_meta["vocab_size"],)
        assert parallel_model.vocab == vocab_meta["vocab"]
        assert parallel_model.vocab_intervals == vocab_meta["vocab_intervals"]

    def test_adaptor_for_continuous_and_train_mode_freezes_discrete_io(
        self, patch_mock_hf
    ):
        text_io = _MockDiscreteIO(vocab_size=100, n_stream=1, modality="text")
        audio_io = _MockDiscreteIO(vocab_size=400, n_stream=4, modality="audio")
        cont_io = _MockContinuousIO(feat_dim=80)
        multimodal_io = nn.ModuleDict(
            {"text": text_io, "discrete_audio": audio_io, "continuous_audio": cont_io}
        )
        vocab_meta = _make_vocab_meta(text_io, audio_io)
        cls = build_parallel_hf_class("mock-model")
        model = cls.from_pretrained(
            "mock-model", multimodal_io=multimodal_io, vocab_meta=vocab_meta
        )
        assert "continuous_audio" in model.adaptor
        assert isinstance(model.adaptor["continuous_audio"], nn.Linear)
        assert model.adaptor["continuous_audio"].in_features == 80

        model.train(True)
        assert not model.multimodal_io_dict["discrete_audio"].training
        assert model.multimodal_io_dict["continuous_audio"].training

        for p in model.multimodal_io_dict["continuous_audio"].parameters():
            p.requires_grad = False
        model.train(True)
        assert not model.multimodal_io_dict["continuous_audio"].training

    def test_tie_word_embeddings_and_z_loss_weight(
        self, patch_mock_hf, model_components
    ):
        multimodal_io, vocab_meta = model_components
        cls = build_parallel_hf_class("mock-model")
        model = cls.from_pretrained(
            "mock-model",
            multimodal_io=multimodal_io,
            vocab_meta=vocab_meta,
            tie_word_embeddings=True,
            z_loss_weight=2.5e-5,
        )
        assert model.lm_head.weight is model.model.embed_tokens.weight
        assert model.z_loss_weight == 2.5e-5

    def test_text_vocab_size_mismatch_raises(self, patch_mock_hf, model_components):
        multimodal_io, vocab_meta = model_components
        bad = dict(vocab_meta)
        bad["text_end"] = bad["text_start"] + 50
        cls = build_parallel_hf_class("mock-model")
        with pytest.raises(ValueError, match="must equal original vocab size"):
            cls.from_pretrained(
                "mock-model", multimodal_io=multimodal_io, vocab_meta=bad
            )

    def test_flash_attention_required_during_training(
        self, patch_mock_hf, model_components, monkeypatch
    ):
        import transformers

        multimodal_io, vocab_meta = model_components

        class _Cfg(_MockConfig):
            _attn_implementation = "sdpa"

        class _BadHFModel(_MockHFModel):
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls(_Cfg())

        monkeypatch.setattr(
            transformers.AutoConfig, "from_pretrained", lambda *a, **kw: _Cfg()
        )
        monkeypatch.setattr(transformers, "MockModel", _BadHFModel)

        cls = build_parallel_hf_class("mock-model")
        with pytest.raises(ValueError, match="Flash Attention"):
            cls.from_pretrained(
                "mock-model", multimodal_io=multimodal_io, vocab_meta=vocab_meta
            )


class TestForwardLossEmbedAndInference:
    def test_forward_and_loss_stats(self, parallel_model):
        seqs = torch.zeros(2, 10, parallel_model.num_stream, dtype=torch.long)
        loss_masks = torch.ones(2, 10, parallel_model.num_stream)

        parallel_model.train()
        parallel_model.reset_loss_stats()
        out = parallel_model(seqs=seqs, loss_masks=loss_masks)
        assert isinstance(out, torch.Tensor)
        assert out.ndim == 0
        assert "ce_loss" in parallel_model._loss_stats
        assert "count" in parallel_model._loss_stats

        parallel_model.reset_loss_stats()
        assert parallel_model._loss_stats == {}

    def test_loss_stream_embeddings_and_accumulation(self, parallel_model):
        B, T = 1, 4
        hidden_dim = parallel_model.config.hidden_size
        last_hidden = torch.randn(B, T, hidden_dim)
        input_ids = torch.zeros(B, T, parallel_model.num_stream, dtype=torch.long)
        loss_mask = torch.ones(B, T, parallel_model.num_stream)

        with torch.no_grad():
            parallel_model.stream_emb.weight.normal_()
        original_weight = parallel_model.stream_emb.weight.detach().clone()

        parallel_model.train()
        parallel_model.reset_loss_stats()
        loss = parallel_model._loss((last_hidden, None), (input_ids, loss_mask), 2.5)
        assert loss.shape == ()
        torch.testing.assert_close(
            _FakeLigerFn.calls[0][0], last_hidden[:, :-1].reshape(-1, hidden_dim)
        )
        expected_mm = last_hidden[:, :-1, None, :] + original_weight[None, None, 1:, :]
        torch.testing.assert_close(
            _FakeLigerFn.calls[1][0], expected_mm.reshape(-1, hidden_dim)
        )
        torch.testing.assert_close(parallel_model.stream_emb.weight, original_weight)

        count_one = float(parallel_model._loss_stats["count"])
        parallel_model._loss((last_hidden, None), (input_ids, loss_mask))
        assert float(parallel_model._loss_stats["count"]) == 2 * count_one

    def test_embed_discrete_and_continuous_features(self, patch_mock_hf):
        text_io = _MockDiscreteIO(vocab_size=100, n_stream=1, modality="text")
        audio_io = _MockDiscreteIO(vocab_size=400, n_stream=4, modality="audio")
        cont_io = _MockContinuousIO(feat_dim=80)
        multimodal_io = nn.ModuleDict(
            {"text": text_io, "discrete_audio": audio_io, "continuous_audio": cont_io}
        )
        vocab_meta = _make_vocab_meta(text_io, audio_io)
        cls = build_parallel_hf_class("mock-model")
        model = cls.from_pretrained(
            "mock-model", multimodal_io=multimodal_io, vocab_meta=vocab_meta
        )

        input_ids = torch.zeros(1, 10, model.num_stream, dtype=torch.long)
        kwargs = {
            "seqs": input_ids,
            "discrete_audio_indices": torch.tensor([[0, 2, 3]]),
            "discrete_audio_feats": torch.randn(1, 3, 80),
            "discrete_audio_lengths": torch.tensor([3]),
            "continuous_audio_indices": torch.tensor([[0, 5, 3]]),
            "continuous_audio_feats": torch.randn(1, 3, 80),
            "continuous_audio_lengths": torch.tensor([3]),
        }
        embeds = model._embed(input_ids, kwargs)
        assert embeds.shape == (1, 10, model.config.hidden_size)

    def test_prepare_inference_and_logits_to_token(self, parallel_model):
        parallel_model.prepare_inference()
        for attr in (
            "assistant_token",
            "audio_token",
            "text_token",
            "eos_token",
            "eot_token",
            "modality_mask",
        ):
            assert hasattr(parallel_model, attr)
        assert parallel_model.assistant_token.shape == (1, 1, parallel_model.num_stream)

        logits = torch.randn(1, 1, parallel_model.num_stream, len(parallel_model.vocab))
        greedy = parallel_model._logits_to_token(logits, temperature=0, topk=1)
        assert torch.equal(greedy, logits.argmax(-1))

        torch.manual_seed(42)
        sampled = parallel_model._logits_to_token(logits, temperature=1.0, topk=10)
        assert sampled.shape == (1, 1, parallel_model.num_stream)
        assert (sampled >= 0).all()
        assert (sampled < len(parallel_model.vocab)).all()

    @pytest.mark.parametrize(
        "modalities,endings,expected",
        [
            (["text"], ["eot", "eos"], ["text"]),
            (["text", "audio"], ["eos", "eot", "eos"], ["text", "audio"]),
            ([], ["eot", "eos"], ["text", "text"]),
        ],
    )
    def test_inference_stops_after_requested_modalities(
        self, parallel_model, monkeypatch, modalities, endings, expected
    ):
        parallel_model.eval()
        parallel_model.prepare_inference()
        # Tied logits select text, the first allowed modality in the test vocabulary.
        with torch.no_grad():
            parallel_model.lm_head.weight.zero_()
        tokens = (getattr(parallel_model, f"{end}_token") for end in endings)
        monkeypatch.setattr(
            parallel_model, "_logits_to_token", lambda logits, **kw: next(tokens)
        )
        options = {"max_step": 1, "min_step": 0, "temperature": 0, "topk": 1}
        config = {"enforce_modality": modalities, "text": options, "audio": options}
        messages, _ = parallel_model.inference(config, seqs=parallel_model.text_token)
        assert [modality for _, modality, _ in messages] == expected


def test_configure_moe_model_preserves_native_experts(moe_model):
    experts = [layer.mlp.experts for layer in moe_model.model.layers]
    parameters = tuple(moe_model.parameters())
    assert moe_model.config._experts_implementation == "eager"

    configured = configure_moe_model(moe_model)
    assert configured is moe_model
    assert configured.load_balancing_loss_func is memory_efficient_load_balancing_loss
    for layer, original in zip(configured.model.layers, experts):
        assert layer.mlp.experts is original
        assert original.config._experts_implementation == "grouped_mm"
    assert len(tuple(configured.parameters())) == len(parameters)

    logits = torch.randn(16, configured.config.num_experts, requires_grad=True)
    loss = configured.load_balancing_loss_func(
        (logits,),
        num_experts=configured.config.num_experts,
        top_k=configured.config.num_experts_per_tok,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


@pytest.fixture
def tiny_qwen3(tmp_path):
    """Build a small real Qwen3 checkpoint directory on disk."""
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=100,
        architectures=["Qwen3ForCausalLM"],
    )
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    return str(tmp_path)


def test_inference_build_without_weights_matches_config_and_buffers(
    tiny_qwen3, monkeypatch
):
    """Skip weight loading when load_pretrained=False while matching architecture."""
    transformers = pytest.importorskip("transformers")
    text_io = _MockDiscreteIO(vocab_size=100, n_stream=1, modality="text")
    vocab_meta = _make_vocab_meta(text_io)

    base = transformers.Qwen3ForCausalLM.from_pretrained(
        tiny_qwen3, attn_implementation="sdpa", dtype="float32"
    ).eval()

    cls = build_parallel_hf_class(tiny_qwen3)
    monkeypatch.setattr(
        transformers.Qwen3ForCausalLM,
        "from_pretrained",
        lambda *a, **k: pytest.fail("loaded base weights"),
    )
    built = cls.from_pretrained(
        tiny_qwen3,
        multimodal_io=nn.ModuleDict({"text": text_io}),
        vocab_meta=vocab_meta,
        is_train=False,
        load_pretrained=False,
        attn_implementation="sdpa",
        dtype="float32",
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()

    assert not any(t.is_meta for t in built.parameters())
    assert not any(t.is_meta for t in built.buffers())
    rebuilt = {"model.embed_tokens.weight", "lm_head.weight"}
    built_state = built.state_dict()
    for name, tensor in base.state_dict().items():
        if name in rebuilt:
            assert built_state[name].shape == (vocab_meta["vocab_size"], 32)
        else:
            assert built_state[name].shape == tensor.shape, name
    built_buffers = dict(built.named_buffers())
    for name, buffer in base.named_buffers():
        torch.testing.assert_close(built_buffers[name], buffer, msg=name)

    stack = {
        name: tensor
        for name, tensor in base.state_dict().items()
        if name.startswith("model.") and name != "model.embed_tokens.weight"
    }
    missing = set(built.load_state_dict(stack, strict=False).missing_keys)
    assert not {name for name in missing if name in stack}
    embeds = torch.randn(1, 5, 32)
    with torch.no_grad():
        torch.testing.assert_close(
            built.model(inputs_embeds=embeds).last_hidden_state,
            base.model(inputs_embeds=embeds).last_hidden_state,
        )


def test_inference_build_auto_dtype_matches_saved_config(tiny_qwen3, monkeypatch):
    """dtype='auto' resolves to the saved checkpoint config dtype without weights."""
    transformers = pytest.importorskip("transformers")
    text_io = _MockDiscreteIO(vocab_size=100, n_stream=1, modality="text")
    vocab_meta = _make_vocab_meta(text_io)

    cls = build_parallel_hf_class(tiny_qwen3)
    monkeypatch.setattr(
        transformers.Qwen3ForCausalLM,
        "from_pretrained",
        lambda *a, **k: pytest.fail("loaded base weights"),
    )
    model = cls.from_pretrained(
        tiny_qwen3,
        multimodal_io=nn.ModuleDict({"text": text_io}),
        vocab_meta=vocab_meta,
        is_train=False,
        load_pretrained=False,
        attn_implementation="sdpa",
        dtype="auto",
    )
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
