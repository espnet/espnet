"""Unit tests for `espnet3.systems.speechlm.src.model.speechlm.lm.loss`."""

from types import SimpleNamespace

import pytest
import torch

from espnet3.systems.speechlm.src.model.speechlm.lm import loss as loss_mod


class _RecordingLiger:
    """Stub replacement for LigerFusedLinearCrossEntropyFunction."""

    def __init__(self):
        self.calls = []
        self.outputs = 3

    def apply(self, *args):
        self.calls.append(args)
        result = (
            torch.tensor(float(len(self.calls)), requires_grad=True),
            torch.tensor(float(len(self.calls))) * args[6],
            torch.zeros(()),
        )
        return result + (None,) if self.outputs == 4 else result


@pytest.fixture
def recording_liger(monkeypatch):
    fake = _RecordingLiger()
    monkeypatch.setattr(loss_mod, "LigerFusedLinearCrossEntropyFunction", fake)
    return fake


ARG_INPUT = 0
ARG_WEIGHT = 1
ARG_TARGET = 2
ARG_CE_WEIGHT = 4
ARG_IGNORE_INDEX = 5
ARG_Z_LOSS_SCALE = 6
ARG_REDUCTION = 8


def _make_inputs(B=1, T=6, N=1, H=8, V=20):
    torch.manual_seed(0)
    hidden = torch.randn(B, T, N, H)
    input_ids = torch.randint(0, V, (B, T, N))
    loss_mask = torch.ones(B, T, N)
    lm_head = torch.randn(V, H)
    return hidden, input_ids, loss_mask, lm_head


def test_missing_liger_raises_import_error(monkeypatch):
    monkeypatch.setattr(loss_mod, "LigerFusedLinearCrossEntropyFunction", None)
    hidden, input_ids, loss_mask, lm_head = _make_inputs()
    with pytest.raises(ImportError, match="liger-kernel"):
        loss_mod.fused_cross_entropy_loss(
            hidden,
            input_ids,
            loss_mask,
            lm_head,
            multimodal_vocab_range=None,
            num_stream=1,
            training=True,
        )


class TestStreamZeroOnly:
    def test_single_call_shift_and_pre_mask(self, recording_liger):
        B, T, N, H, V = 1, 5, 1, 8, 20
        hidden, input_ids, loss_mask, lm_head = _make_inputs(B, T, N, H, V)
        input_ids.fill_(7)
        loss_mask[:, 2, :] = 0
        _, count, stats = loss_mod.fused_cross_entropy_loss(
            hidden,
            input_ids,
            loss_mask,
            lm_head,
            multimodal_vocab_range=None,
            num_stream=1,
            training=True,
            z_loss_weight=1e-5,
        )
        assert len(recording_liger.calls) == 1
        assert recording_liger.calls[0][ARG_INPUT].shape == (B * (T - 1), H)
        assert recording_liger.calls[0][ARG_IGNORE_INDEX] == 0
        assert recording_liger.calls[0][ARG_REDUCTION] == "sum"
        targets = recording_liger.calls[0][ARG_TARGET]
        assert targets[1] == 0
        assert (targets[[0, 2, 3]] == 7).all()
        assert count.item() == (T - 1) - 1
        assert {"z_loss", "z_loss_s0", "acc_layer0"} <= stats.keys()
        assert "z_loss_mm" not in stats


class TestStreamZeroPlusMultimodal:
    def test_two_calls_remap_and_ce_weight_slicing(self, recording_liger):
        B, T, N, H, V = 1, 4, 4, 8, 50
        hidden, input_ids, loss_mask, lm_head = _make_inputs(B, T, N, H, V)
        mm_start, mm_end = 10, 40
        input_ids[:, :, 1:] = 5
        input_ids[0, 2, 1] = 15
        ce_weight = torch.arange(V, dtype=torch.float32)

        _, _, stats = loss_mod.fused_cross_entropy_loss(
            hidden,
            input_ids,
            loss_mask,
            lm_head,
            multimodal_vocab_range=(mm_start, mm_end),
            num_stream=N,
            training=True,
            ce_weight=ce_weight,
            z_loss_weight=1e-5,
        )
        assert len(recording_liger.calls) == 2
        assert recording_liger.calls[1][ARG_WEIGHT].shape == (mm_end - mm_start, H)
        assert recording_liger.calls[1][ARG_IGNORE_INDEX] == -100
        mm_targets = recording_liger.calls[1][ARG_TARGET]
        assert (mm_targets == -100).any()
        assert (mm_targets == 15 - mm_start).any()
        assert torch.equal(
            recording_liger.calls[1][ARG_CE_WEIGHT], ce_weight[mm_start:mm_end]
        )
        assert "z_loss_mm" in stats


@pytest.mark.parametrize("outputs", [3, 4])
@pytest.mark.parametrize("z_weight", [0.0, 1e-5])
@pytest.mark.parametrize("streams", [1, 4])
def test_liger_returns_and_z_loss_statistics(
    recording_liger, outputs, z_weight, streams
):
    recording_liger.outputs = outputs
    hidden, input_ids, loss_mask, lm_head = _make_inputs(N=streams, V=50)
    loss, _, stats = loss_mod.fused_cross_entropy_loss(
        hidden,
        input_ids,
        loss_mask,
        lm_head,
        multimodal_vocab_range=(10, 40) if streams > 1 else None,
        num_stream=streams,
        training=True,
        z_loss_weight=z_weight,
    )
    expected = 3.0 if streams > 1 else 1.0
    assert loss.item() == pytest.approx(expected)
    assert stats["z_loss"].item() == pytest.approx(expected * z_weight)
    assert stats["z_loss_s0"].item() == pytest.approx(1.0 if z_weight else 0.0)
    if streams > 1:
        assert stats["z_loss_mm"].item() == pytest.approx(2.0 if z_weight else 0.0)
    for value in stats.values():
        assert torch.isfinite(value).all()


def test_dtensor_lm_head_materializes_full_tensor(recording_liger):
    hidden, input_ids, loss_mask, _ = _make_inputs()

    class _FakeDTensor:
        def __init__(self, tensor):
            self._tensor = tensor
            self.full_tensor_calls = 0
            self.device_mesh = SimpleNamespace(ndim=1)

        def full_tensor(self, *, grad_placements=None):
            self.full_tensor_calls += 1
            return self._tensor

    materialized = torch.randn(20, 8)
    fake = _FakeDTensor(materialized)
    loss_mod.fused_cross_entropy_loss(
        hidden,
        input_ids,
        loss_mask,
        fake,
        multimodal_vocab_range=None,
        num_stream=1,
        training=True,
    )
    assert fake.full_tensor_calls == 1
    assert recording_liger.calls[0][ARG_WEIGHT].shape == materialized.shape


def test_load_balancing_loss_empty_uniform_and_skewed():
    assert loss_mod.memory_efficient_load_balancing_loss(None, num_experts=4) == 0.0
    assert loss_mod.memory_efficient_load_balancing_loss((), num_experts=4) == 0.0
    assert (
        loss_mod.memory_efficient_load_balancing_loss(
            [torch.randn(4, 4)], num_experts=4
        )
        == 0.0
    )

    zeros = (torch.zeros(8, 4, requires_grad=True),)
    loss = loss_mod.memory_efficient_load_balancing_loss(zeros, num_experts=4, top_k=2)
    assert loss.ndim == 0
    assert torch.isclose(loss, torch.tensor(2.0))
    loss.backward()
    assert zeros[0].grad is not None

    skewed = torch.tensor([[10.0, 10.0, -10.0, -10.0]] * 6)
    uniform = torch.zeros(6, 4)
    loss_skewed = loss_mod.memory_efficient_load_balancing_loss(
        (skewed,), num_experts=4, top_k=2
    )
    loss_uniform = loss_mod.memory_efficient_load_balancing_loss(
        (uniform,), num_experts=4, top_k=2
    )
    assert loss_skewed > loss_uniform
    multi = loss_mod.memory_efficient_load_balancing_loss(
        (skewed, uniform), num_experts=4, top_k=2
    )
    assert multi.ndim == 0
    assert multi.item() != loss_skewed.item()
