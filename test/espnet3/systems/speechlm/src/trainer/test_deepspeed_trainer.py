"""Unit tests for `espnet3.systems.speechlm.src.trainer.deepspeed_trainer`."""

import importlib
import importlib.machinery
import json
import sys
import types
from unittest.mock import MagicMock, call, patch

import pytest
import torch
import torch.nn as nn


class _MockEngine(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = model

    def forward(self, **kwargs):
        return self.module(**kwargs)

    def train(self, mode=True):
        self.module.train(mode)
        return self

    def eval(self):
        self.module.eval()
        return self

    def backward(self, loss):
        loss.backward()

    def step(self):
        pass

    def get_lr(self):
        return [1e-4]

    def get_global_grad_norm(self):
        return 0.0

    def save_checkpoint(self, path, client_state=None):
        pass

    def load_checkpoint(self, path):
        return None, None

    def parameters(self):
        return self.module.parameters()

    def named_parameters(self):
        return self.module.named_parameters()


def _make_fake_deepspeed():
    ds = types.ModuleType("deepspeed")
    ds.__spec__ = importlib.machinery.ModuleSpec("deepspeed", loader=None)
    ds.initialize = lambda model=None, model_parameters=None, config=None, **kw: (
        _MockEngine(model),
        None,
        None,
        None,
    )
    return ds


def _make_fake_wandb():
    wb = types.ModuleType("wandb")
    wb.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)
    wb.run = object()
    wb.config = MagicMock()
    wb.log = MagicMock()
    return wb


@pytest.fixture
def ds_mod(monkeypatch):
    """Import deepspeed_trainer with strictly scoped deepspeed/wandb stubs."""
    mod_name = "espnet3.systems.speechlm.src.trainer.deepspeed_trainer"
    monkeypatch.setitem(sys.modules, "deepspeed", _make_fake_deepspeed())
    monkeypatch.setitem(sys.modules, "wandb", _make_fake_wandb())
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    mod = importlib.import_module(mod_name)
    try:
        yield mod
    finally:
        sys.modules.pop(mod_name, None)


class _SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.freeze_me = nn.Linear(4, 4)

    def forward(self, **kwargs):
        x = kwargs.get("seqs", torch.zeros(1, 4))
        x = x.float().reshape(x.shape[0], -1)[:, :4]
        loss = self.linear(x).sum()
        return {"loss": loss, "stats": {"loss": loss.detach()}}


class _MockDataFactory:
    def __init__(self, num_batches=2):
        self._num_batches = num_batches

    def build_iter(self, global_step=0, length=None):
        for _ in range(self._num_batches):
            yield {
                "seqs": torch.randn(2, 5, 1),
                "loss_masks": torch.ones(2, 5, 1),
            }


def _make_trainer_args(tmp_path):
    ds_config = {
        "train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    }
    config_path = tmp_path / "ds_config.json"
    config_path.write_text(json.dumps(ds_config))
    return {
        "max_step": 4,
        "save_interval": 2,
        "log_interval": 1,
        "deepspeed_config": str(config_path),
        "freeze_param": [],
    }


@pytest.fixture
def trainer(ds_mod, tmp_path):
    return ds_mod.DeepSpeedTrainer(
        train_data_factory=_MockDataFactory(num_batches=2),
        valid_data_factories={"dev": _MockDataFactory(num_batches=1)},
        model=_SimpleModel(),
        resume_path=None,
        output_dir=tmp_path / "output",
        trainer_args=_make_trainer_args(tmp_path),
    )


def test_init_creates_dir_and_freezes_params(ds_mod, tmp_path):
    model = _SimpleModel()
    args = _make_trainer_args(tmp_path)
    args["freeze_param"] = ["freeze_me"]
    trainer = ds_mod.DeepSpeedTrainer(
        train_data_factory=_MockDataFactory(),
        valid_data_factories={},
        model=model,
        resume_path=None,
        output_dir=tmp_path / "out_freeze",
        trainer_args=args,
    )
    assert (tmp_path / "out_freeze" / "checkpoints").exists()
    for name, param in model.named_parameters():
        assert param.requires_grad == (not name.startswith("freeze_me"))
    assert trainer.dtype == torch.float32


def test_load_checkpoint_variants(ds_mod, tmp_path):
    # Directory checkpoints (picks latest)
    out_dir = tmp_path / "out_dirs"
    for step in (3, 7, 5):
        (out_dir / "checkpoints" / f"step_{step}").mkdir(parents=True)
    tr = ds_mod.DeepSpeedTrainer(
        train_data_factory=_MockDataFactory(),
        valid_data_factories={},
        model=_SimpleModel(),
        resume_path=None,
        output_dir=out_dir,
        trainer_args=_make_trainer_args(tmp_path),
    )
    assert tr.global_step == 0

    # File checkpoint (.pt)
    src = _SimpleModel()
    ckpt_file = tmp_path / "model.pt"
    torch.save({"module": src.state_dict()}, ckpt_file)
    tr_file = ds_mod.DeepSpeedTrainer(
        train_data_factory=_MockDataFactory(),
        valid_data_factories={},
        model=_SimpleModel(),
        resume_path=ckpt_file,
        output_dir=tmp_path / "out_file",
        trainer_args=_make_trainer_args(tmp_path),
    )
    assert tr_file.global_step == 0


def test_all_reduce_stats_and_train_dtype(ds_mod, trainer):
    stats = {"loss": torch.tensor(1.0)}
    trainer._all_reduce_stats(stats)
    assert stats["loss"].item() == 1.0

    dist_stats = {"loss": torch.tensor(4.0), "acc": torch.tensor(2.0)}
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch(
            "torch.distributed.all_reduce",
            return_value=MagicMock(wait=lambda: None),
        ),
    ):
        with pytest.raises(AssertionError, match="Expected tensor for stat 'loss'"):
            trainer._all_reduce_stats({"loss": 1.0})
        trainer._all_reduce_stats(dist_stats)
    assert dist_stats["loss"].item() == 2.0
    assert dist_stats["acc"].item() == 1.0

    assert ds_mod.DeepSpeedTrainer.train_dtype(None, {"bf16": {"enabled": True}}) == (
        torch.bfloat16
    )
    assert ds_mod.DeepSpeedTrainer.train_dtype(None, {"fp16": {"enabled": True}}) == (
        torch.float16
    )
    assert ds_mod.DeepSpeedTrainer.train_dtype(None, {}) == torch.float


@pytest.mark.parametrize(
    "start, max_step, requests, checkpoints",
    [
        (4, 5, [(4, 1)], [5]),
        (0, 5, [(0, 2), (2, 2), (4, 1)], [2, 4, 5]),
        (0, 4, [(0, 2), (2, 2)], [2, 4]),
        (5, 5, [], []),
    ],
)
def test_train_valid_and_run_save_checkpoint(
    ds_mod, trainer, start, max_step, requests, checkpoints
):
    trainer.global_step = start
    trainer.max_step = max_step
    factory = trainer.train_data_factory
    with (
        patch.object(
            ds_mod, "to_device", side_effect=lambda batch, device, dtype=None: batch
        ),
        patch("torch.distributed.get_rank", return_value=0),
        # The fake factory always yields two batches, even for a shorter request.
        patch.object(factory, "build_iter", wraps=factory.build_iter) as build_iter,
        patch.object(trainer.model_engine, "step") as step_engine,
        patch.object(trainer.model_engine, "save_checkpoint") as save,
    ):
        trainer.run()

    assert build_iter.call_args_list == [
        call(global_step=offset, length=length) for offset, length in requests
    ]
    assert step_engine.call_count == max_step - start
    assert trainer.global_step == max_step
    assert save.call_args_list == [
        call(
            trainer.output_dir / "checkpoints" / f"step_{step}",
            client_state={"global_step": step},
        )
        for step in checkpoints
    ]
    if checkpoints:
        logged = [entry.args[0] for entry in ds_mod.wandb.log.call_args_list]
        assert any("train/loss" in entry for entry in logged)
        assert any(k.startswith("val/") for entry in logged for k in entry)


def test_train_at_max_step_requests_no_batches(trainer):
    trainer.global_step = trainer.max_step
    with (
        patch.object(trainer.train_data_factory, "build_iter") as build_iter,
        patch.object(trainer.model_engine, "train") as train_mode,
    ):
        trainer.train()

    build_iter.assert_not_called()
    train_mode.assert_not_called()
    assert trainer.global_step == trainer.max_step
