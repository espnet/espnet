"""CPU tests for `espnet3.systems.speechlm.src.model.speechlm.parallel_utils.qwen3`."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

pytest.importorskip("torchtitan", reason="torchtitan not installed")
qwen3_moe = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")

from espnet3.systems.speechlm.src.model.speechlm.parallel_utils.qwen3 import (  # noqa: E402
    _is_moe_layer,
    apply_activation_checkpoint_qwen3,
    apply_fsdp_qwen3,
    apply_torch_compile_qwen3,
    parallelize_qwen3_hf,
)

_skip_no_set_lru_cache = pytest.mark.skipif(
    not hasattr(torch._C._dynamo.eval_frame, "_set_lru_cache"),
    reason="torch._C._dynamo.eval_frame._set_lru_cache unavailable on this torch",
)


def _make_moe_block(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2):
    config = qwen3_moe.Qwen3MoeConfig(
        num_experts=num_experts,
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        num_experts_per_tok=top_k,
    )
    return qwen3_moe.Qwen3MoeSparseMoeBlock(config)


class _MockDenseLayer(nn.Module):
    def __init__(self, hidden_size=8):
        super().__init__()
        self.mlp = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        return self.mlp(x)


class _MockMoeLayer(nn.Module):
    def __init__(self, num_experts=4, hidden_size=8, intermediate_size=16):
        super().__init__()
        self.mlp = _make_moe_block(num_experts, hidden_size, intermediate_size)

    def forward(self, x):
        return self.mlp(x)


class _MockHFModel(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        self.model.norm = nn.LayerNorm(8)
        self.model.embed_tokens = nn.Embedding(100, 8)
        self.lm_head = nn.Linear(8, 100, bias=False)


class TestIsMoeLayer:
    def test_dense_moe_and_missing_attrs(self):
        assert _is_moe_layer(_MockDenseLayer()) is False
        assert _is_moe_layer(_MockMoeLayer()) is True
        assert _is_moe_layer(nn.Module()) is False
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(4, 4)
        assert _is_moe_layer(layer) is False


class TestApplyActivationCheckpoint:
    def _build_model(self, num_layers=4):
        return _MockHFModel([_MockDenseLayer() for _ in range(num_layers)])

    def test_ratio_zero_half_full_and_identity(self):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointWrapper,
        )

        m0 = self._build_model(4)
        orig = list(m0.model.layers)
        assert list(apply_activation_checkpoint_qwen3(m0, 0.0).model.layers) == orig

        m1 = self._build_model(4)
        out1 = apply_activation_checkpoint_qwen3(m1, 1.0)
        assert all(isinstance(layer, CheckpointWrapper) for layer in out1.model.layers)

        m_half = self._build_model(4)
        out_half = apply_activation_checkpoint_qwen3(m_half, 0.5)
        assert (
            sum(isinstance(layer, CheckpointWrapper) for layer in out_half.model.layers)
            == 2
        )

        m_id = _MockHFModel(
            [_MockDenseLayer(), nn.Identity(), _MockDenseLayer(), nn.Identity()]
        )
        out_id = apply_activation_checkpoint_qwen3(m_id, 1.0)
        assert isinstance(out_id.model.layers[0], CheckpointWrapper)
        assert isinstance(out_id.model.layers[1], nn.Identity)
        assert isinstance(out_id.model.layers[2], CheckpointWrapper)
        assert isinstance(out_id.model.layers[3], nn.Identity)

    def test_list_config_and_moe_modes(self):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointWrapper,
        )

        model = self._build_model(4)
        model.stage_idx = 1
        out = apply_activation_checkpoint_qwen3(model, [0.0, 1.0, 0.0], vpp_index=0)
        assert (
            sum(isinstance(layer, CheckpointWrapper) for layer in out.model.layers) == 4
        )

        m_both = _MockHFModel([_MockMoeLayer(), _MockDenseLayer(), _MockDenseLayer()])
        out_both = apply_activation_checkpoint_qwen3(
            m_both, ac_config=0.34, mode="moe_and_full"
        )
        assert (
            sum(isinstance(layer, CheckpointWrapper) for layer in out_both.model.layers)
            >= 1
        )

        m_moe = _MockHFModel([_MockMoeLayer(), _MockDenseLayer()])
        out_moe = apply_activation_checkpoint_qwen3(m_moe, ac_config=1.0, mode="moe")
        assert not isinstance(out_moe.model.layers[0], CheckpointWrapper)
        assert isinstance(out_moe.model.layers[0].mlp, CheckpointWrapper)
        assert isinstance(out_moe.model.layers[1], CheckpointWrapper)


@_skip_no_set_lru_cache
def test_apply_torch_compile_skips_identity_and_wraps_layers():
    model = _MockHFModel([_MockDenseLayer(), nn.Identity(), _MockDenseLayer()])
    out = apply_torch_compile_qwen3(model, titan_config={})
    assert isinstance(out.model.layers[1], nn.Identity)
    assert hasattr(out.model.layers[0], "_orig_mod")
    assert hasattr(out.model.layers[2], "_orig_mod")


def test_parallelize_qwen3_hf_ac_and_compile(monkeypatch):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )
    from torchtitan.distributed import ParallelDims

    pd = ParallelDims(
        dp_replicate=1,
        dp_shard=1,
        cp=1,
        tp=1,
        pp=1,
        ep=1,
        etp=1,
        world_size=1,
    )
    model = _MockHFModel([_MockDenseLayer(), _MockDenseLayer()])
    monkeypatch.setattr(model, "cuda", lambda: model)
    out = parallelize_qwen3_hf(
        model,
        parallel_dims=pd,
        titan_config={"activation_checkpoint": 1.0, "compile": False},
    )
    assert all(isinstance(layer, CheckpointWrapper) for layer in out.model.layers)


def test_tied_fsdp_setup_owns_shared_weight_once(monkeypatch):
    """Keep the tied head alias out of root sharding and forward prefetch."""
    model = _MockHFModel([_MockDenseLayer()])
    model.lm_head.weight = model.model.embed_tokens.weight
    model.stream_emb = nn.Embedding(4, 8)
    mesh = object()
    parallel_dims = SimpleNamespace(
        pp_enabled=False,
        dp_replicate_enabled=False,
        get_mesh=lambda name: mesh,
    )
    calls = []

    def record_shard(module, **kwargs):
        calls.append((module, kwargs))
        module.set_modules_to_forward_prefetch = Mock()
        module.set_modules_to_backward_prefetch = Mock()

    monkeypatch.setattr(nn.Module, "to", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    with patch(
        "espnet3.systems.speechlm.src.model.speechlm.parallel_utils.qwen3.fully_shard",
        side_effect=record_shard,
    ):
        assert apply_fsdp_qwen3(model, parallel_dims, {}) is model

    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert sum(module is model.model.embed_tokens for module, _ in calls) == 1
    assert all(module is not model.lm_head for module, _ in calls)
    root_kwargs = next(kwargs for module, kwargs in calls if module is model)
    assert root_kwargs["ignored_params"] == {model.lm_head.weight}
    layer = model.model.layers[0]
    layer.set_modules_to_forward_prefetch.assert_called_once_with(
        [model.model.norm, model.stream_emb]
    )


def test_untied_fsdp_setup_shards_embed_and_head(monkeypatch):
    """Untied models shard embed_tokens, layers, norm, stream_emb, and lm_head."""
    model = _MockHFModel([_MockDenseLayer(), _MockDenseLayer()])
    model.stream_emb = nn.Embedding(4, 8)
    model.adaptor = nn.ModuleDict({"continuous_audio": nn.Linear(8, 8)})
    mesh = object()
    parallel_dims = SimpleNamespace(
        pp_enabled=False,
        dp_replicate_enabled=True,
        get_mesh=lambda name: mesh,
    )
    calls = []

    def record_shard(module, **kwargs):
        calls.append((module, kwargs))
        module.set_modules_to_forward_prefetch = Mock()
        module.set_modules_to_backward_prefetch = Mock()

    monkeypatch.setattr(nn.Module, "to", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    with patch(
        "espnet3.systems.speechlm.src.model.speechlm.parallel_utils.qwen3.fully_shard",
        side_effect=record_shard,
    ):
        assert apply_fsdp_qwen3(model, parallel_dims, {}) is model

    sharded_modules = [module for module, _ in calls]
    assert model.model.embed_tokens in sharded_modules
    assert model.lm_head in sharded_modules
    assert model.stream_emb in sharded_modules
    assert model.model.norm in sharded_modules
    assert model in sharded_modules
