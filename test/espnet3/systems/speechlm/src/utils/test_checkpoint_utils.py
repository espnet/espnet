"""Unit tests for `espnet3.systems.speechlm.src.utils.checkpoint_utils`."""

import pytest
import torch

from espnet3.systems.speechlm.src.utils.checkpoint_utils import (
    latest_checkpoint,
    load_checkpoint,
)


def test_latest_checkpoint_single_stage(tmp_path):
    assert latest_checkpoint(tmp_path) is None

    step_2 = tmp_path / "checkpoints" / "step_2"
    step_2.mkdir(parents=True)
    (step_2 / ".metadata").touch()

    # Higher step without .metadata is incomplete and ignored.
    step_10 = tmp_path / "checkpoints" / "step_10"
    step_10.mkdir(parents=True)
    assert latest_checkpoint(tmp_path) == step_2

    (step_10 / ".metadata").touch()
    assert latest_checkpoint(tmp_path) == step_10


def test_latest_checkpoint_pipeline_parallel(tmp_path):
    step_3 = tmp_path / "checkpoints" / "step_3"
    (step_3 / "pp_00_02").mkdir(parents=True)
    (step_3 / "pp_01_02").mkdir(parents=True)
    (step_3 / "pp_00_02" / ".metadata").touch()
    # Incomplete: pp_01_02/.metadata is missing.
    assert latest_checkpoint(tmp_path, pp_degree=2) is None

    (step_3 / "pp_01_02" / ".metadata").touch()
    assert latest_checkpoint(tmp_path, pp_degree=2) == step_3

    with pytest.raises(ValueError, match="pp_degree"):
        latest_checkpoint(tmp_path, pp_degree=0)


def test_load_checkpoint_loads_module_state_dict(tmp_path):
    src = torch.nn.Linear(3, 2)
    dst = torch.nn.Linear(3, 2)
    ckpt = tmp_path / "model.pt"
    torch.save({"module": src.state_dict()}, ckpt)

    loaded = load_checkpoint(dst, ckpt)
    assert loaded is dst
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v)

    bad = tmp_path / "bad.pt"
    torch.save({"weights": src.state_dict()}, bad)
    with pytest.raises(KeyError):
        load_checkpoint(dst, bad)
