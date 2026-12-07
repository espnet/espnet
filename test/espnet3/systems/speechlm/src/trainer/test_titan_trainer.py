"""Unit tests for `espnet3.systems.speechlm.src.trainer.titan_trainer`."""

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

pytest.importorskip("torchtitan.distributed.parallel_dims")

from espnet3.systems.speechlm.src.trainer import titan_trainer as mod  # noqa: E402
from espnet3.systems.speechlm.src.trainer.titan_trainer import (  # noqa: E402
    TitanTrainer,
    reinit_model,
)


class _SimpleModel(nn.Module):
    def __init__(self, with_embed=False):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.layernorm_weight = nn.Parameter(torch.zeros(4))
        self.some_bias = nn.Parameter(torch.ones(4))
        if with_embed:
            self.embed_tokens = nn.Embedding(10, 4)


class _TrainingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.seen = []
        self.reset_loss_stats()

    def reset_loss_stats(self):
        self._loss_stats = {"loss": torch.tensor(0.0), "count": torch.tensor(0.0)}

    def set_requires_all_reduce(self, enabled):
        pass

    def set_is_last_backward(self, enabled):
        pass

    def forward(self, value, loss_scale=1.0, **kwargs):
        self.seen.append(int(value))
        loss = (self.weight - value.float()).square()
        self._loss_stats["loss"] += loss.detach()
        self._loss_stats["count"] += 1
        return loss * loss_scale


class _Batches:
    def build_iter(self, global_step=0, length=2):
        return [
            {
                "value": torch.tensor(value),
                "loss_masks": torch.ones(1, 1, 1),
                "data_stats": {"tokens": torch.tensor(4.0)},
            }
            for value in range(global_step, global_step + length)
        ]


def _make_bare_trainer(**attrs):
    t = TitanTrainer.__new__(TitanTrainer)
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


def _make_run_trainer(global_step, max_step, tmp_path=None):
    trainer = _make_bare_trainer(
        model=_TrainingModel(),
        train_data_factory=_Batches(),
        valid_data_factories={"dev": _Batches()},
        global_step=global_step,
        max_step=max_step,
        save_interval=2,
        gradient_accumulation_steps=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        storage_dtype=torch.float32,
        dp_pg=None,
        dp_size=1,
        max_norm=1.0,
        global_rank=0,
        log_interval=1,
        gc_freq=2,
        output_dir=tmp_path,
        parallel_dims=SimpleNamespace(fsdp_enabled=False, pp_enabled=False),
    )
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda step: 1.0
    )
    return trainer


class TestInitAndFreeze:
    def test_requires_wandb_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mod.wandb, "run", None)
        with pytest.raises(RuntimeError, match="wandb must be initialized"):
            TitanTrainer(
                train_data_factory=_Batches(),
                valid_data_factories={},
                model=_SimpleModel(),
                resume_path=None,
                output_dir=tmp_path,
                trainer_args={
                    "max_step": 2,
                    "save_interval": 1,
                    "log_interval": 1,
                },
            )

    def test_init_freezes_params_and_builds_components(self, tmp_path, monkeypatch):
        class _FakeMesh:
            def get_group(self):
                return None

            def size(self):
                return 1

        fake_dims = SimpleNamespace(
            fsdp_enabled=False,
            dp_shard=1,
            dp_replicate=1,
            pp_enabled=False,
            get_optional_mesh=lambda name: _FakeMesh(),
        )
        fake_cfg = MagicMock()
        monkeypatch.setattr(mod.wandb, "run", object())
        monkeypatch.setattr(mod.wandb, "config", fake_cfg)
        monkeypatch.setattr(mod, "init_parallel_dims", lambda cfg: (fake_dims, 0, 0))
        monkeypatch.setitem(
            mod.parallel_strategies, "dummy", lambda m, pd, cfg, **kw: m
        )
        monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)

        model = _SimpleModel()
        gc_was_enabled = gc.isenabled()
        try:
            trainer = TitanTrainer(
                train_data_factory=_Batches(),
                valid_data_factories={},
                model=model,
                resume_path=None,
                output_dir=tmp_path,
                trainer_args={
                    "max_step": 4,
                    "save_interval": 2,
                    "log_interval": 1,
                    "freeze_param": ["linear"],
                    "titan_config": {
                        "parallel_strategy": "dummy",
                        "mixed_precision_param": "float32",
                    },
                    "optimizer": {"lr": 1e-4},
                    "lr_scheduler": {"warmup_steps": 1},
                },
            )
        finally:
            if gc_was_enabled:
                gc.enable()

        assert (tmp_path / "checkpoints").is_dir()
        assert not model.linear.weight.requires_grad
        assert not model.linear.bias.requires_grad
        assert model.some_bias.requires_grad
        assert trainer.dp_size == 1
        fake_cfg.update.assert_called_once()


class TestNativeInitializationAndCheckpoints:
    @pytest.mark.parametrize("wrapped", [False, True])
    def test_loads_weights_and_preserves_fresh_optimizer(self, tmp_path, wrapped):
        source = _SimpleModel()
        target = _SimpleModel()
        checkpoint = tmp_path / "model.pt"
        state = source.state_dict()
        torch.save({"module": state} if wrapped else state, checkpoint)
        optimizer = torch.optim.AdamW(target.parameters())
        trainer = _make_bare_trainer(
            model=target, output_dir=tmp_path, optimizer=optimizer, global_step=0
        )
        trainer._load_checkpoint(checkpoint)
        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, source.state_dict()[name])
        assert trainer.global_step == 0
        assert not optimizer.state

    def test_missing_or_invalid_native_checkpoints_fail(self, tmp_path):
        trainer = _make_bare_trainer(model=_SimpleModel(), output_dir=tmp_path)
        with pytest.raises(FileNotFoundError, match="does not exist"):
            trainer._load_checkpoint(tmp_path / "missing.pt")

        empty_ckpt = tmp_path / "empty.pt"
        torch.save({"module": {}}, empty_ckpt)
        with pytest.raises(ValueError, match="nonempty state dict"):
            trainer._load_checkpoint(empty_ckpt)

        partial_ckpt = tmp_path / "partial.pt"
        torch.save(
            {"module": {"linear.weight": trainer.model.linear.weight}}, partial_ckpt
        )
        with pytest.raises(RuntimeError, match="Missing key"):
            trainer._load_checkpoint(partial_ckpt)

    def test_resume_latest_complete_checkpoint_and_save(self, tmp_path):
        source = _SimpleModel()
        source_optimizer = torch.optim.AdamW(source.parameters())
        source_scheduler = torch.optim.lr_scheduler.LambdaLR(
            source_optimizer, lambda step: 1.0 / (step + 1)
        )
        target = _SimpleModel()
        optimizer = torch.optim.AdamW(target.parameters())
        trainer = _make_bare_trainer(
            model=target,
            output_dir=tmp_path,
            optimizer=optimizer,
            lr_scheduler=torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: 1.0 / (step + 1)
            ),
            global_step=0,
            global_rank=0,
        )
        trainer._load_checkpoint(None)
        assert trainer.global_step == 0

        for step in (2, 10):
            while source_scheduler.last_epoch < step:
                source_optimizer.zero_grad()
                sum(p.square().sum() for p in source.parameters()).backward()
                source_optimizer.step()
                source_scheduler.step()
            dcp.save(
                {
                    "model": source.state_dict(),
                    "optimizer": get_optimizer_state_dict(source, source_optimizer),
                    "lr_scheduler": source_scheduler.state_dict(),
                    "global_step": step,
                },
                checkpoint_id=tmp_path / "checkpoints" / f"step_{step}",
                no_dist=True,
            )
        for name in ("step_11", "step_old"):
            path = tmp_path / "checkpoints" / name
            path.mkdir()
            if name == "step_old":
                (path / ".metadata").touch()

        trainer._load_checkpoint(None)
        assert trainer.global_step == 10
        assert trainer.lr_scheduler.state_dict() == source_scheduler.state_dict()
        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, source.state_dict()[name])

        trainer.global_step = 12
        with patch.object(mod.dist, "barrier"):
            trainer._save_checkpoint(12)
        assert (tmp_path / "checkpoints" / "step_12" / ".metadata").is_file()


class TestReinitModel:
    def test_skipped_when_missing_or_non_normal(self):
        model = _SimpleModel()
        before = model.linear.weight.detach().clone()
        reinit_model(model, {})
        assert torch.equal(model.linear.weight, before)
        reinit_model(model, {"model_init": "xavier"})
        assert torch.equal(model.linear.weight, before)

    def test_applies_normal_init_without_dist(self):
        model = _SimpleModel()
        with patch.object(mod.dist, "is_initialized", return_value=False):
            reinit_model(model, {"model_init": "normal", "model_init_std": 0.01})
        assert torch.allclose(model.linear.bias, torch.zeros_like(model.linear.bias))
        assert torch.allclose(model.some_bias, torch.zeros_like(model.some_bias))
        assert torch.allclose(
            model.layernorm_weight, torch.ones_like(model.layernorm_weight)
        )
        assert model.linear.weight.abs().max().item() < 1.0

        with patch.object(mod.dist, "is_initialized", return_value=False):
            reinit_model(model, {"model_init": "normal"})
        assert torch.isfinite(model.linear.weight).all()


class TestAllReduceStats:
    def test_skips_collective_when_dp_pg_is_none(self):
        trainer = _make_bare_trainer(
            dp_pg=None,
            dp_size=1,
            device=torch.device("cpu"),
            count_normalized_keys={"loss", "acc"},
        )
        stats = {
            "loss": torch.tensor(6.0),
            "acc": torch.tensor(4.0),
            "count": torch.tensor(2.0),
            "effective_tokens": torch.tensor(20.0),
        }
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.all_reduce") as mock_reduce,
        ):
            trainer._all_reduce_stats(stats, grad_accum=2)
            mock_reduce.assert_not_called()
        assert stats["loss"] == pytest.approx(3.0)
        assert stats["acc"] == pytest.approx(2.0)
        assert stats["effective_tokens"] == pytest.approx(10.0)

    def test_early_return_when_not_initialized(self):
        trainer = _make_bare_trainer(dp_pg=None, dp_size=1, device=torch.device("cpu"))
        stats = {"loss": torch.tensor(2.0), "count": torch.tensor(4.0)}
        with patch.object(mod.dist, "is_initialized", return_value=False):
            trainer._all_reduce_stats(stats, grad_accum=1)
        assert stats["loss"].item() == pytest.approx(2.0)

    def test_normalization_with_dp_group_and_scalar_coercion(self):
        trainer = _make_bare_trainer(
            dp_pg="dp_group", dp_size=2, device=torch.device("cpu")
        )
        stats = {
            "loss": 8.0,
            "acc_layer0": torch.tensor(6.0),
            "other_stat": torch.tensor(4.0),
            "count": 4.0,
        }
        with (
            patch.object(mod.dist, "is_initialized", return_value=True),
            patch.object(
                mod.dist,
                "all_reduce",
                return_value=SimpleNamespace(wait=lambda: None),
            ) as mock_reduce,
        ):
            trainer._all_reduce_stats(stats, grad_accum=2)
        assert mock_reduce.called
        assert "count" not in stats
        assert stats["loss"].item() == pytest.approx(2.0)
        assert stats["acc_layer0"].item() == pytest.approx(1.5)
        assert stats["other_stat"].item() == pytest.approx(1.0)


class TestBuildOptimizerScheduler:
    def _build(self, trainer_args, model=None):
        trainer = _make_bare_trainer(
            model=model or _SimpleModel(),
            trainer_args=trainer_args,
            max_step=100,
            global_rank=0,
        )
        with patch.object(mod.torch.cuda, "is_available", return_value=False):
            trainer._build_optimizer_scheduler()
        return trainer

    def test_builds_adamw_groups_and_cosine_decay(self):
        model = _SimpleModel(with_embed=True)
        trainer = self._build(
            {
                "optimizer": {"lr": 1.0, "weight_decay": 0.05},
                "lr_scheduler": {
                    "warmup_steps": 10,
                    "min_lr_ratio": 0.1,
                    "decay_end_step": 30,
                },
            },
            model=model,
        )
        assert isinstance(trainer.optimizer, torch.optim.AdamW)
        assert len(trainer.optimizer.param_groups) == 2
        no_decay_ids = {id(p) for p in trainer.optimizer.param_groups[1]["params"]}
        embed_ids = {id(p) for p in model.embed_tokens.parameters()}
        assert embed_ids.issubset(no_decay_ids)

        fn = trainer.lr_scheduler.lr_lambdas[0]
        assert fn(0) == pytest.approx(0.0)
        assert fn(5) == pytest.approx(0.5)
        assert fn(10) == pytest.approx(1.0)
        assert fn(30) == pytest.approx(0.1, abs=1e-6)
        assert fn(50) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "start,end,expected", [(0, 3, list(range(6))), (3, 5, [6, 7, 8, 9])]
)
def test_train_step_accounting_and_logging(start, end, expected):
    trainer = _make_run_trainer(start, end)
    logged = []
    with (
        patch.object(mod.dist, "all_reduce"),
        patch.object(
            mod.wandb, "log", side_effect=lambda d, step=None: logged.append(d)
        ),
    ):
        while trainer.global_step < trainer.max_step:
            trainer.train()
    assert trainer.global_step == end
    assert trainer.model.seen == expected
    assert torch.isfinite(trainer.model.weight)
    assert any("train/lr" in entry for entry in logged)


def test_exhausted_iterator_does_not_advance_optimizer():
    trainer = _make_run_trainer(0, 2)
    original = trainer.model.weight.detach().clone()
    with (
        patch.object(trainer.train_data_factory, "build_iter", return_value=iter(())),
        patch.object(mod.dist, "all_reduce"),
        pytest.raises(RuntimeError, match="iterator ended"),
    ):
        trainer.train()
    assert trainer.global_step == 0
    assert trainer.lr_scheduler.last_epoch == 0
    torch.testing.assert_close(trainer.model.weight, original)


def test_valid_and_run_loop(tmp_path):
    trainer = _make_run_trainer(0, 2, tmp_path=tmp_path)
    logged = []
    saved = []
    with (
        patch.object(mod.dist, "all_reduce"),
        patch.object(
            mod.wandb, "log", side_effect=lambda d, step=None: logged.append(d)
        ),
        patch.object(
            trainer, "_save_checkpoint", side_effect=lambda step: saved.append(step)
        ),
    ):
        trainer.run()
    assert trainer.global_step == 2
    assert saved == [2]
    assert any("val/dev/loss" in entry for entry in logged)
    assert any("train/loss" in entry for entry in logged)


def test_forward_batch_uses_autocast_when_dtype_differs():
    trainer = _make_run_trainer(0, 1)
    trainer.dtype = torch.bfloat16
    trainer.storage_dtype = torch.float32
    out = trainer._forward_batch({"value": torch.tensor(1.0), "loss_scale": 1.0})
    assert torch.isfinite(out)
