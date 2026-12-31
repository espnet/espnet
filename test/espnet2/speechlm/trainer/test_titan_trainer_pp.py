"""Tests for espnet2/speechlm/trainer/titan_trainer_pp.py.

CPU-only coverage of TitanPPTrainer methods that don't require a live
process group or pipeline schedule. Heavy paths (__init__, train,
_save_checkpoint, _load_checkpoint) need torchtitan pipeline machinery
and CUDA, which aren't available in CI.
"""

from unittest.mock import MagicMock, call, patch

import pytest
import torch

from espnet2.speechlm.trainer.titan_trainer_pp import TitanPPTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class _FakeParallelDims:
    def __init__(self, dp_replicate_enabled=False):
        self.dp_replicate_enabled = dp_replicate_enabled

    def get_mesh(self, name):
        class _Mesh:
            def __init__(self, tag):
                self.tag = tag

            def get_group(self):
                return f"group_{self.tag}"

        # name is either "fsdp" or ["dp_replicate", "fsdp"]
        return _Mesh("_".join(name) if isinstance(name, list) else name)


def _make_bare_trainer(**attrs):
    """Instantiate TitanPPTrainer without running __init__."""
    t = TitanPPTrainer.__new__(TitanPPTrainer)
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


# ---------------------------------------------------------------------------
# valid — pure no-op
# ---------------------------------------------------------------------------
class TestValid:
    def test_returns_none(self):
        trainer = _make_bare_trainer()
        assert trainer.valid() is None


# ---------------------------------------------------------------------------
# _pp_checkpoint_dir
# ---------------------------------------------------------------------------
class TestPpCheckpointDir:
    @pytest.mark.parametrize(
        "pp_rank, pp_degree, step, expected",
        [
            (0, 1, 5, "checkpoints/step_5/pp_00_01"),
            (0, 4, 100, "checkpoints/step_100/pp_00_04"),
            (3, 4, 12, "checkpoints/step_12/pp_03_04"),
            (10, 16, 99999, "checkpoints/step_99999/pp_10_16"),
        ],
    )
    def test_path_format(self, tmp_path, pp_rank, pp_degree, step, expected):
        trainer = _make_bare_trainer(
            output_dir=tmp_path,
            pp_rank=pp_rank,
            pp_degree=pp_degree,
        )
        got = trainer._pp_checkpoint_dir(step)
        assert got == tmp_path / expected


# ---------------------------------------------------------------------------
# _pp_process_group
# ---------------------------------------------------------------------------
class TestPpProcessGroup:
    def test_fsdp_mesh_when_no_replicate(self):
        trainer = _make_bare_trainer(
            parallel_dims=_FakeParallelDims(dp_replicate_enabled=False),
        )
        assert trainer._pp_process_group() == "group_fsdp"

    def test_dp_replicate_fsdp_mesh_when_replicate(self):
        trainer = _make_bare_trainer(
            parallel_dims=_FakeParallelDims(dp_replicate_enabled=True),
        )
        assert trainer._pp_process_group() == "group_dp_replicate_fsdp"


# ---------------------------------------------------------------------------
# _broadcast_stats_across_pp
# ---------------------------------------------------------------------------
class TestBroadcastStatsAcrossPp:
    def test_merges_keys_with_count_normalized(self):
        trainer = _make_bare_trainer(
            pp_degree=2,
            pp_pg=None,
            device=torch.device("cpu"),
        )
        stats = {"loss": torch.tensor(1.5), "my_custom": torch.tensor(7.0)}

        with patch(
            "espnet2.speechlm.trainer.titan_trainer_pp.dist.broadcast"
        ) as mock_bcast:
            mock_bcast.return_value = None
            result = trainer._broadcast_stats_across_pp(stats)

        # result has the union of count_normalized_keys and input keys
        expected_keys = set(TitanPPTrainer.count_normalized_keys) | set(stats)
        assert set(result) == expected_keys
        # All values are Python floats
        for v in result.values():
            assert isinstance(v, float)
        # Values present in stats preserved
        assert result["loss"] == pytest.approx(1.5)
        assert result["my_custom"] == pytest.approx(7.0)
        # Keys missing from stats default to 0.0
        assert result["z_loss"] == pytest.approx(0.0)

    def test_accepts_plain_float_values(self):
        """Non-tensor values in stats should be coerced to tensors."""
        trainer = _make_bare_trainer(
            pp_degree=3,
            pp_pg=None,
            device=torch.device("cpu"),
        )
        stats = {"loss": 2.0, "extra": 4.0}

        with patch(
            "espnet2.speechlm.trainer.titan_trainer_pp.dist.broadcast",
            return_value=None,
        ):
            result = trainer._broadcast_stats_across_pp(stats)

        assert result["loss"] == pytest.approx(2.0)
        assert result["extra"] == pytest.approx(4.0)

    def test_src_is_last_pp_rank(self):
        """broadcast should be called with group_src = pp_degree - 1."""
        trainer = _make_bare_trainer(
            pp_degree=4,
            pp_pg="mock_pg",
            device=torch.device("cpu"),
        )
        stats = {"loss": torch.tensor(0.5)}

        with patch(
            "espnet2.speechlm.trainer.titan_trainer_pp.dist.broadcast"
        ) as mock_bcast:
            mock_bcast.return_value = None
            trainer._broadcast_stats_across_pp(stats)

        # group_src should be 3 (pp_degree - 1) for every call
        for broadcast in mock_bcast.call_args_list:
            assert broadcast.kwargs["group_src"] == 3
            assert broadcast.kwargs["group"] == "mock_pg"


# ---------------------------------------------------------------------------
# train / run — step accounting
# ---------------------------------------------------------------------------
class _FakeStage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))
        self._loss_stats = {"loss": torch.tensor(1.0), "count": torch.tensor(1.0)}

    def reset_loss_stats(self):
        pass


class TestRunStepAccounting:
    @pytest.mark.parametrize(
        "start, max_step, requests, checkpoints",
        [
            (4, 5, [(16, 4)], [5]),
            (0, 5, [(0, 8), (8, 8), (16, 4)], [2, 4, 5]),
            (0, 4, [(0, 8), (8, 8)], [2, 4]),
            (5, 5, [], []),
        ],
    )
    def test_run_counts_microbatches_and_stops_at_max_step(
        self, start, max_step, requests, checkpoints
    ):
        """Offsets and lengths count micro-batches; saving stops at max_step."""
        lr_scheduler = MagicMock()
        lr_scheduler.get_last_lr.return_value = [1e-4]
        trainer = _make_bare_trainer(
            model=torch.nn.ModuleList([_FakeStage()]),
            count_normalized_keys={"loss"},
            gradient_accumulation_steps=4,
            save_interval=2,
            global_step=start,
            max_step=max_step,
            device=torch.device("cpu"),
            dtype=torch.float32,
            dp_pg="dp_group",
            dp_size=1,
            pp_has_last_stage=True,
            max_norm=1.0,
            global_rank=0,
            log_interval=100,
            gc_freq=100,
            parallel_dims=MagicMock(),
            optimizer=MagicMock(),
            lr_scheduler=lr_scheduler,
            pp_schedule=MagicMock(),
            train_data_factory=MagicMock(),
        )
        batch = {"loss_masks": torch.ones(1, 2, 1)}
        trainer.train_data_factory.build_iter.side_effect = (
            lambda global_step, length: [batch] * length
        )

        with (
            patch("espnet2.speechlm.trainer.titan_trainer_pp.dist.all_reduce"),
            patch(
                "espnet2.speechlm.trainer.titan_trainer_pp.dist_utils.clip_grad_norm_",
                return_value=torch.tensor(0.5),
            ),
            patch.object(trainer, "_all_reduce_stats"),
            patch.object(
                trainer, "_broadcast_stats_across_pp", return_value={"loss": 1.0}
            ),
            patch.object(trainer, "_save_checkpoint") as save,
        ):
            trainer.run()

        assert trainer.train_data_factory.build_iter.call_args_list == [
            call(global_step=offset, length=length) for offset, length in requests
        ]
        assert trainer.pp_schedule.step.call_count == max_step - start
        assert trainer.optimizer.step.call_count == max_step - start
        assert trainer.global_step == max_step
        assert save.call_args_list == [call(step) for step in checkpoints]

    def test_train_at_max_step_requests_no_batches(self):
        trainer = _make_bare_trainer(
            model=MagicMock(),
            train_data_factory=MagicMock(),
            pp_schedule=MagicMock(),
            gradient_accumulation_steps=4,
            save_interval=2,
            global_step=5,
            max_step=5,
        )

        trainer.train()

        trainer.train_data_factory.build_iter.assert_not_called()
        trainer.model.train.assert_not_called()
        trainer.pp_schedule.step.assert_not_called()
        assert trainer.global_step == 5
