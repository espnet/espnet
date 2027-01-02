"""CPU tests for SpeechLM pipeline-parallel utilities."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

pytest.importorskip("torchtitan", reason="torchtitan not installed")


class TestBuildPipeline:
    def test_single_stage_path_and_unwrap(self):
        from espnet3.systems.speechlm.src.model.speechlm.parallel_utils import pipeline

        stage_model = nn.Linear(4, 4)
        stage_model.pp_rank = 0
        stage_model.pp_degree = 2
        stage_model.is_last_stage = True

        pd = MagicMock()
        mesh = MagicMock()
        mesh.get_group.return_value = None
        pd.get_mesh.return_value = mesh

        class _FakeSchedule:
            def __init__(self, stage, n_microbatches, loss_fn, scale_grads):
                self.stage = stage
                self.n_microbatches = n_microbatches
                self.loss_fn = loss_fn
                self.scale_grads = scale_grads

        with (
            patch.object(pipeline, "get_schedule_class", return_value=_FakeSchedule),
            patch.object(pipeline, "PipelineStage", return_value=MagicMock()),
            patch.object(
                pipeline,
                "PipelineScheduleMulti",
                new=type("_DummyMulti", (), {}),
            ),
        ):
            schedule, has_last = pipeline.build_pipeline(
                stage_model,
                parallel_dims=pd,
                titan_config={"pp_schedule": "1F1B"},
                n_microbatches=4,
            )
            assert isinstance(schedule, _FakeSchedule)
            assert has_last is True
            t = torch.tensor(3.14)
            assert schedule.loss_fn(t, None) is t
            assert schedule.loss_fn((t,), None) is t

            schedule_wrapped, _ = pipeline.build_pipeline(
                nn.ModuleList([stage_model]),
                parallel_dims=pd,
                titan_config={"pp_schedule": "1F1B"},
                n_microbatches=2,
            )
            assert isinstance(schedule_wrapped, _FakeSchedule)

    def test_multi_stage_path_and_validations(self):
        from torch.distributed.pipelining.schedules import PipelineScheduleMulti

        from espnet3.systems.speechlm.src.model.speechlm.parallel_utils import pipeline

        chunk0 = nn.Linear(4, 4)
        chunk0.stage_idx = 0
        chunk0.num_virtual_stages = 2
        chunk0.is_last_stage = False
        chunk1 = nn.Linear(4, 4)
        chunk1.stage_idx = 1
        chunk1.num_virtual_stages = 2
        chunk1.is_last_stage = True
        chunks = nn.ModuleList([chunk0, chunk1])

        pd = MagicMock()
        mesh = MagicMock()
        mesh.get_group.return_value = None
        pd.get_mesh.return_value = mesh

        class _FakeMulti(PipelineScheduleMulti):
            def __init__(self, stages, n_microbatches, loss_fn, scale_grads):
                self.stages = stages
                self.n_microbatches = n_microbatches
                self.loss_fn = loss_fn

        with (
            patch.object(pipeline, "get_schedule_class", return_value=_FakeMulti),
            patch.object(pipeline, "PipelineStage", return_value=MagicMock()),
        ):
            schedule, has_last = pipeline.build_pipeline(
                chunks,
                parallel_dims=pd,
                titan_config={"pp_schedule": "Interleaved1F1B"},
                n_microbatches=4,
            )
            assert has_last is True
            assert schedule.n_microbatches == 4
            t = torch.tensor(1.0)
            assert schedule.loss_fn(t, None) is t

            with pytest.raises(AssertionError, match="divisible"):
                pipeline.build_pipeline(
                    chunks,
                    parallel_dims=pd,
                    titan_config={"pp_schedule": "Interleaved1F1B"},
                    n_microbatches=3,
                )

        class _FakeSingle:
            def __init__(self, *a, **k):
                pass

        with (
            patch.object(pipeline, "get_schedule_class", return_value=_FakeSingle),
            patch.object(
                pipeline,
                "PipelineScheduleMulti",
                new=type("_DummyMulti", (), {}),
            ),
        ):
            with pytest.raises(AssertionError, match="expects 1 model"):
                pipeline.build_pipeline(
                    chunks,
                    parallel_dims=pd,
                    titan_config={},
                    n_microbatches=2,
                )
