"""CPU tests for SpeechLM parallel dimensions initialization."""

from unittest.mock import patch

import pytest

from espnet3.systems.speechlm.src.model.speechlm.parallel_utils import parallel_dims


class TestInitParallelDims:
    def test_valid_1d_and_2d_configs(self):
        from torchtitan.distributed import ParallelDims

        with (
            patch.object(parallel_dims.dist, "get_world_size", return_value=4),
            patch.object(parallel_dims.dist, "get_rank", return_value=1),
            patch.object(parallel_dims.torch.cuda, "current_device", return_value=0),
            patch.object(ParallelDims, "build_mesh") as mock_mesh,
        ):
            dims, local_rank, global_rank = parallel_dims.init_parallel_dims(
                {"dp_shard": 4}
            )
        assert isinstance(dims, ParallelDims)
        assert dims.dp_shard == 4
        assert dims.dp_replicate == 1
        assert (local_rank, global_rank) == (0, 1)
        mock_mesh.assert_called_once()

        with (
            patch.object(parallel_dims.dist, "get_world_size", return_value=8),
            patch.object(parallel_dims.dist, "get_rank", return_value=3),
            patch.object(parallel_dims.torch.cuda, "current_device", return_value=3),
            patch.object(ParallelDims, "build_mesh") as mock_mesh_2d,
        ):
            dims_2d, local_2d, global_2d = parallel_dims.init_parallel_dims(
                {"dp_replicate": 2, "dp_shard": 4}
            )
        assert dims_2d.dp_replicate == 2
        assert dims_2d.dp_shard == 4
        assert (local_2d, global_2d) == (3, 3)
        mock_mesh_2d.assert_called_once()

    def test_rejects_expert_parallelism(self):
        with pytest.raises(ValueError, match="expert parallelism"):
            parallel_dims.init_parallel_dims({"dp_shard": 2, "ep": 2})

    def test_rejects_dp_replicate_without_fsdp(self):
        from torchtitan.distributed import ParallelDims

        with (
            patch.object(parallel_dims.dist, "get_world_size", return_value=2),
            patch.object(parallel_dims.dist, "get_rank", return_value=0),
            patch.object(parallel_dims.torch.cuda, "current_device", return_value=0),
            pytest.raises(ValueError, match="without sharding"),
        ):
            parallel_dims.init_parallel_dims({"dp_replicate": 2, "dp_shard": 1})

        with (
            patch.object(parallel_dims.dist, "get_world_size", return_value=1),
            patch.object(parallel_dims.dist, "get_rank", return_value=0),
            patch.object(parallel_dims.torch.cuda, "current_device", return_value=0),
            patch.object(ParallelDims, "build_mesh"),
        ):
            dims, local_rank, global_rank = parallel_dims.init_parallel_dims({})
        assert isinstance(dims, ParallelDims)
        assert (local_rank, global_rank) == (0, 0)
