"""Unit tests for `espnet3.systems.speechlm.src.model.speechlm.lm.parallel_pp`."""

import copy

import pytest
import torch
import torch.nn as nn

from espnet3.systems.speechlm.src.model.speechlm.lm.parallel import (
    build_parallel_hf_class,
)
from espnet3.systems.speechlm.src.model.speechlm.lm.parallel_pp import (
    _merge_router_logits,
    build_parallel_pp_hf_class,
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


@pytest.fixture
def patch_mock_hf(monkeypatch):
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


class TestMergeRouterLogits:
    def test_merge_variants(self):
        assert _merge_router_logits(None, None) is None
        local = torch.zeros(3, 4)
        assert _merge_router_logits(None, local) is local
        prev = torch.ones(2, 4)
        assert _merge_router_logits(prev, None) is prev
        out = _merge_router_logits(prev, local)
        assert out.shape == (5, 4)
        assert torch.equal(out[:2], prev)
        assert torch.equal(out[2:], local)


class TestBuildAndPruneToStage:
    def _make_toy_pp_model(self, num_layers=4):
        class _Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList(
                    [nn.Linear(4, 4) for _ in range(num_layers)]
                )
                self.embed_tokens = nn.Embedding(10, 4)
                self.norm = nn.LayerNorm(4)

        class _Outer(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _Inner()
                self.lm_head = nn.Linear(4, 10, bias=False)
                self.stream_emb = nn.Embedding(2, 4)
                self.multimodal_io_dict = nn.ModuleDict({"text": nn.Linear(1, 1)})
                self.adaptor = nn.ModuleDict({})
                self.register_buffer("vocab_weight", torch.ones(10))

        return _Outer()

    def test_subclass_hierarchy(self, patch_mock_hf):
        pp_cls = build_parallel_pp_hf_class("mock-model")
        base_cls = build_parallel_hf_class("mock-model")
        assert issubclass(pp_cls, _MockHFModel)
        assert issubclass(base_cls, _MockHFModel)

    def test_prune_middle_first_last_and_single_stage(self, patch_mock_hf):
        prune = build_parallel_pp_hf_class("mock-model")._prune_to_stage

        # Middle stage
        mid = self._make_toy_pp_model(4)
        orig = list(mid.model.layers)
        prune(mid, 1, 3, is_first_stage=False, is_last_stage=False)
        assert isinstance(mid.model.layers[0], nn.Identity)
        assert mid.model.layers[1] is orig[1]
        assert mid.model.layers[2] is orig[2]
        assert isinstance(mid.model.layers[3], nn.Identity)
        assert mid.model.embed_tokens is None
        assert mid.multimodal_io_dict is None
        assert mid.adaptor is None
        assert mid.lm_head is None
        assert mid.stream_emb is None
        assert mid.model.norm is None
        assert mid.vocab_weight is None

        # First stage
        first = self._make_toy_pp_model(4)
        prune(first, 0, 2, is_first_stage=True, is_last_stage=False)
        assert first.model.embed_tokens is not None
        assert first.multimodal_io_dict is not None
        assert first.adaptor is not None
        assert first.lm_head is None
        assert first.stream_emb is None
        assert first.model.norm is None

        # Last stage
        last = self._make_toy_pp_model(4)
        prune(last, 2, 4, is_first_stage=False, is_last_stage=True)
        assert last.lm_head is not None
        assert last.stream_emb is not None
        assert last.model.norm is not None
        assert last.model.embed_tokens is None
        assert last.multimodal_io_dict is None
        assert last.adaptor is None

        # Single stage
        single = self._make_toy_pp_model(4)
        prune(single, 0, 4, is_first_stage=True, is_last_stage=True)
        assert all(not isinstance(layer, nn.Identity) for layer in single.model.layers)
        assert single.model.embed_tokens is not None
        assert single.lm_head is not None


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
        per = self._vocab_size // self._n_stream
        return [(i * per, (i + 1) * per) for i in range(self._n_stream)]

    def get_stream_weight(self):
        return [1.0] * self._n_stream

    def encode_batch(self, feats, lengths):
        return torch.zeros(feats.shape[0], 3, self._n_stream, dtype=torch.long)

    def copy_for_worker(self):
        return self

    def feature_dim(self):
        return None

    def dummy_forward(self, ref_tensor=None):
        return torch.zeros(1, requires_grad=True)


def test_forward_single_stage_delegates_to_super(patch_mock_hf, monkeypatch):
    class _FakeLigerFn:
        @staticmethod
        def apply(*args):
            return (
                torch.zeros((), requires_grad=True),
                torch.zeros(()),
                torch.zeros(()),
            )

    monkeypatch.setattr(
        "espnet3.systems.speechlm.src.model.speechlm.lm.loss."
        "LigerFusedLinearCrossEntropyFunction",
        _FakeLigerFn,
    )
    text_io = _MockDiscreteIO(vocab_size=100, n_stream=1, modality="text")
    audio_io = _MockDiscreteIO(vocab_size=400, n_stream=4, modality="audio")
    vocab = ["<|pad|>"] + [f"<|sp_{i}|>" for i in range(1, 256)]
    text_start = 256
    vocab.extend(text_io.get_vocabulary())
    text_end = len(vocab)
    mm_start = len(vocab)
    vocab.extend(audio_io.get_vocabulary())
    mm_end = len(vocab)
    vocab_meta = {
        "vocab": vocab,
        "vocab_intervals": {
            "special_token": [(0, 256)],
            "text": [
                (text_start + s, text_start + e)
                for s, e in text_io.get_stream_interval()
            ],
            "discrete_audio": [
                (mm_start + s, mm_start + e) for s, e in audio_io.get_stream_interval()
            ],
        },
        "vocab_weight": torch.ones(len(vocab), dtype=torch.float32),
        "vocab_size": len(vocab),
        "mm_start": mm_start,
        "mm_end": mm_end,
        "text_start": text_start,
        "text_end": text_end,
        "num_stream": 4,
    }
    parallel_cls = build_parallel_hf_class("mock-model")
    model = parallel_cls.from_pretrained(
        "mock-model",
        multimodal_io=nn.ModuleDict({"text": text_io, "discrete_audio": audio_io}),
        vocab_meta=vocab_meta,
    )
    pp_cls = build_parallel_pp_hf_class("mock-model")
    model.__class__ = pp_cls
    model.pp_rank = 0
    model.pp_degree = 1
    model.is_first_stage = True
    model.is_last_stage = True
    model.stage_idx = 0
    model.num_virtual_stages = 1
    model.z_loss_weight = 0.0

    seqs = torch.zeros(1, 5, 4, dtype=torch.long)
    loss_masks = torch.ones(1, 5, 4)
    model.train()
    model.reset_loss_stats()
    out = model(seqs=seqs, loss_masks=loss_masks)
    assert isinstance(out, torch.Tensor)
    assert out.ndim == 0


@pytest.mark.parametrize("ac_mode", [None, "full", "moe"])
def test_pp_replica_preserves_router_loss_and_gradients(moe_model, tmp_path, ac_mode):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    moe_model.config.save_pretrained(tmp_path)
    pp_cls = build_parallel_pp_hf_class(str(tmp_path))
    vocab_size = moe_model.config.vocab_size
    vocab_meta = {
        "vocab_size": vocab_size,
        "num_stream": 1,
        "mm_start": vocab_size,
        "mm_end": vocab_size,
        "vocab_weight": torch.ones(vocab_size),
        "vocab": [],
        "vocab_intervals": {},
    }
    replica = pp_cls._empty_init(str(tmp_path), {}, vocab_meta)
    assert all(parameter.is_meta for parameter in replica.parameters())
    gates = []
    for layer in replica.model.layers:
        assert layer.mlp.experts.config._experts_implementation == "grouped_mm"
        gates.append(layer.mlp.gate)
    replica.config._experts_implementation = "eager"

    replica.model.load_state_dict(moe_model.model.state_dict(), assign=True)
    replica.model.rotary_emb = copy.deepcopy(moe_model.model.rotary_emb)
    if ac_mode == "full":
        for i, layer in enumerate(replica.model.layers):
            replica.model.layers[i] = checkpoint_wrapper(layer)
    elif ac_mode == "moe":
        for layer in replica.model.layers:
            layer.mlp = checkpoint_wrapper(layer.mlp)

    inputs = torch.randn(2, 8, moe_model.config.hidden_size)
    position_ids = torch.arange(8).expand(2, -1)
    reference = moe_model.model(
        inputs_embeds=inputs,
        position_ids=position_ids,
        output_router_logits=True,
        use_cache=False,
    )
    expected_logits = torch.cat(reference.router_logits, dim=0)
    expected_loss = replica.load_balancing_loss_func(
        reference.router_logits, num_experts=4, top_k=2
    )
    expected_gradients = torch.autograd.grad(
        expected_loss, [layer.mlp.gate.weight for layer in moe_model.model.layers]
    )

    for _ in range(2):
        _, logits = replica._run_decoder_layers(inputs, position_ids)
        torch.testing.assert_close(logits, expected_logits)
        loss = replica.load_balancing_loss_func((logits,), num_experts=4, top_k=2)
        torch.testing.assert_close(loss, expected_loss)
        gradients = torch.autograd.grad(loss, [gate.weight for gate in gates])
        for actual, expected in zip(gradients, expected_gradients):
            assert torch.isfinite(actual).all()
            assert actual.abs().sum() > 0
            torch.testing.assert_close(actual, expected)
        assert all(len(gate._forward_hooks) == 1 for gate in gates)
