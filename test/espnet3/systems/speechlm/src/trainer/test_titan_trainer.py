"""Unit tests for `espnet3.systems.speechlm.src.trainer.titan_trainer`."""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torchtitan.distributed.parallel_dims")

from espnet3.systems.speechlm.src.trainer.titan_trainer import (  # noqa: E402
    TitanTrainer,
)


def test_all_reduce_stats_skips_collective_when_dp_pg_is_none():
    """PP-only runs (dp_size=1, dp_pg=None) must not call dist.all_reduce."""
    trainer = TitanTrainer.__new__(TitanTrainer)
    trainer.dp_pg = None
    trainer.dp_size = 1
    trainer.device = torch.device("cpu")
    trainer.count_normalized_keys = {"loss", "acc"}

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


def test_build_optimizer_scheduler_and_cosine_decay():
    model = torch.nn.Linear(4, 4)
    trainer = TitanTrainer.__new__(TitanTrainer)
    trainer.model = model
    trainer.trainer_args = {
        "optimizer": {"lr": 1e-3, "weight_decay": 0.01},
        "lr_scheduler": {"warmup_steps": 2, "min_lr_ratio": 0.1},
    }
    trainer.global_rank = 0
    trainer.max_step = 10
    trainer.global_step = 0
    trainer._build_optimizer_scheduler()

    assert trainer.optimizer is not None
    assert trainer.lr_scheduler is not None
    # Warmup step 0 starts below peak lr and reaches peak after warmup_steps.
    lrs = []
    for _ in range(4):
        lrs.append(trainer.lr_scheduler.get_last_lr()[0])
        trainer.lr_scheduler.step()
    assert lrs[0] < lrs[2]
    assert lrs[2] == pytest.approx(1e-3)
