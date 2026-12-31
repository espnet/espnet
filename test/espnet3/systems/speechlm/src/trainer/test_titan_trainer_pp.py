"""Unit tests for `espnet3.systems.speechlm.src.trainer.titan_trainer_pp`."""

from unittest.mock import MagicMock, call, patch

import pytest
import torch

pytest.importorskip("torchtitan.distributed.parallel_dims")

from espnet3.systems.speechlm.src.trainer import titan_trainer_pp as mod  # noqa: E402
from espnet3.systems.speechlm.src.trainer.titan_trainer_pp import (  # noqa: E402
    TitanPPTrainer,
)


def _fake_pp_dims(pp_rank: int = 0, pp_degree: int = 2, dp_replicate: bool = False):
    pp_mesh = MagicMock()
    pp_mesh.get_group.return_value = "pp_group"
    pp_mesh.size.return_value = pp_degree
    pp_mesh.get_local_rank.return_value = pp_rank

    fsdp_mesh = MagicMock()
    fsdp_mesh.get_group.return_value = "fsdp_group"

    loss_mesh = MagicMock()
    loss_mesh.get_group.return_value = "loss_group"

    dims = MagicMock()
    dims.dp_replicate_enabled = dp_replicate

    def _get_mesh(name):
        if name == "pp":
            return pp_mesh
        if name == "fsdp":
            return fsdp_mesh
        flat = MagicMock()
        flat.get_group.return_value = "flattened_dp_group"
        sub = MagicMock()
        sub._flatten.return_value = flat
        return sub

    dims.get_mesh.side_effect = _get_mesh
    dims.get_optional_mesh.return_value = loss_mesh if dp_replicate else None
    return dims


def test_valid_is_noop():
    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    assert trainer.valid() is None


@pytest.mark.parametrize(
    "pp_rank, pp_degree, step, expected",
    [
        (0, 1, 5, "checkpoints/step_5/pp_00_01"),
        (3, 4, 12, "checkpoints/step_12/pp_03_04"),
        (10, 16, 99999, "checkpoints/step_99999/pp_10_16"),
    ],
)
def test_pp_checkpoint_dir_format(tmp_path, pp_rank, pp_degree, step, expected):
    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    trainer.output_dir = tmp_path
    trainer.pp_rank = pp_rank
    trainer.pp_degree = pp_degree
    assert trainer._pp_checkpoint_dir(step) == tmp_path / expected


def test_broadcast_stats_across_pp():
    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    trainer.pp_degree = 4
    trainer.pp_pg = "mock_pg"
    trainer.device = torch.device("cpu")
    stats = {"loss": 1.5, "my_custom": torch.tensor(7.0)}

    with patch.object(mod.dist, "broadcast", return_value=None) as mock_bcast:
        result = trainer._broadcast_stats_across_pp(stats)

    expected_keys = set(TitanPPTrainer.count_normalized_keys) | set(stats)
    assert set(result) == expected_keys
    assert all(isinstance(v, float) for v in result.values())
    assert result["loss"] == pytest.approx(1.5)
    assert result["my_custom"] == pytest.approx(7.0)
    assert result["z_loss"] == pytest.approx(0.0)
    for broadcast in mock_bcast.call_args_list:
        assert broadcast.kwargs["group_src"] == 3
        assert broadcast.kwargs["group"] == "mock_pg"


def test_load_checkpoint_initializes_pp_topology_and_validates_resume_path(tmp_path):
    """_load_checkpoint must work even when called inside super().__init__()."""
    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    trainer.parallel_dims = _fake_pp_dims(pp_rank=1, pp_degree=2)
    trainer.output_dir = tmp_path

    trainer._load_checkpoint(None)
    assert trainer.pp_rank == 1
    assert trainer.pp_degree == 2

    with pytest.raises(FileNotFoundError, match="does not exist"):
        trainer._load_checkpoint(tmp_path / "missing_step")

    file_ckpt = tmp_path / "weights.pt"
    file_ckpt.touch()
    with pytest.raises(ValueError, match="must be a DCP directory"):
        trainer._load_checkpoint(file_ckpt)


def test_pp_process_group_handles_fsdp_and_hsdp():
    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    trainer.parallel_dims = _fake_pp_dims(dp_replicate=False)
    assert trainer._pp_process_group() == "fsdp_group"

    trainer.parallel_dims = _fake_pp_dims(dp_replicate=True)
    assert trainer._pp_process_group() == "loss_group"

    trainer.parallel_dims.get_optional_mesh.return_value = None
    assert trainer._pp_process_group() == "flattened_dp_group"


@pytest.mark.parametrize(
    "start, max_step, requests, checkpoints",
    [
        (4, 5, [(16, 4)], [5]),
        (0, 5, [(0, 8), (8, 8), (16, 4)], [2, 4, 5]),
        (0, 4, [(0, 8), (8, 8)], [2, 4]),
        (5, 5, [], []),
    ],
)
def test_pp_run_counts_microbatches_without_dp_reduce(
    start, max_step, requests, checkpoints
):
    class _FakeStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self._loss_stats = {"loss": torch.tensor(1.0), "count": torch.tensor(1.0)}

        def reset_loss_stats(self):
            pass

    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    trainer.model = torch.nn.ModuleList([_FakeStage()])
    trainer.count_normalized_keys = {"loss"}
    trainer.gradient_accumulation_steps = 4
    trainer.save_interval = 2
    trainer.global_step = start
    trainer.max_step = max_step
    trainer.device = torch.device("cpu")
    trainer.dtype = torch.float32
    trainer.dp_pg = None
    trainer.dp_size = 1
    trainer.pp_pg = "pp_group"
    trainer.pp_degree = 2
    trainer.pp_has_last_stage = True
    trainer.max_norm = 1.0
    trainer.global_rank = 0
    trainer.log_interval = 100
    trainer.gc_freq = 100
    trainer.parallel_dims = _fake_pp_dims()
    trainer.optimizer = MagicMock()
    trainer.lr_scheduler = MagicMock()
    trainer.lr_scheduler.get_last_lr.return_value = [1e-4]
    trainer.pp_schedule = MagicMock()

    batch = {"loss_masks": torch.ones(1, 2, 1)}
    trainer.train_data_factory = MagicMock()
    trainer.train_data_factory.build_iter.side_effect = (
        lambda global_step, length: [batch] * length
    )

    with (
        patch("torch.distributed.all_reduce") as mock_reduce,
        patch(
            "espnet3.systems.speechlm.src.trainer.titan_trainer_pp.dist_utils.clip_grad_norm_",
            return_value=torch.tensor(0.5),
        ),
        patch.object(trainer, "_broadcast_stats_across_pp", return_value={"loss": 1.0}),
        patch("wandb.log"),
        patch.object(trainer, "_save_checkpoint") as save,
    ):
        trainer.run()

    mock_reduce.assert_not_called()
    assert trainer.train_data_factory.build_iter.call_args_list == [
        call(global_step=offset, length=length) for offset, length in requests
    ]
    assert trainer.pp_schedule.step.call_count == max_step - start
    assert trainer.optimizer.step.call_count == max_step - start
    assert trainer.global_step == max_step
    assert save.call_args_list == [call(step) for step in checkpoints]


def test_pp_train_at_max_step_requests_no_batches():
    trainer = TitanPPTrainer.__new__(TitanPPTrainer)
    trainer.model = MagicMock()
    trainer.train_data_factory = MagicMock()
    trainer.pp_schedule = MagicMock()
    trainer.gradient_accumulation_steps = 4
    trainer.save_interval = 2
    trainer.global_step = 5
    trainer.max_step = 5

    trainer.train()

    trainer.train_data_factory.build_iter.assert_not_called()
    trainer.model.train.assert_not_called()
    trainer.pp_schedule.step.assert_not_called()
    assert trainer.global_step == 5
