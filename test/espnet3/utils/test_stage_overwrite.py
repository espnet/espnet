import pytest
from omegaconf import OmegaConf

from espnet3.utils.stages_utils import (
    _guard_existing_stage_node,
    _mark_stage_complete,
)


def _write_snapshot(node, stage, config):
    node.mkdir(parents=True, exist_ok=True)
    (node / f"{stage}.yaml").write_text(
        OmegaConf.to_yaml(config, resolve=True),
        encoding="utf-8",
    )


def test_completed_inference_node_is_immutable(tmp_path):
    node = tmp_path / "infer"
    config = OmegaConf.create({"inference_dir": str(node)})
    _write_snapshot(node, "infer", config)
    (node / "infer.done").write_text("done\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="completed stage node"):
        _guard_existing_stage_node(
            stage="infer",
            log_dir=node,
            config=config,
            rank=0,
        )


def test_completed_node_error_explains_careful_done_marker_recovery(tmp_path):
    node = tmp_path / "infer"
    config = OmegaConf.create({"inference_dir": str(node)})
    _write_snapshot(node, "infer", config)
    done = node / "infer.done"
    done.write_text("done\n", encoding="utf-8")

    with pytest.raises(RuntimeError) as error:
        _guard_existing_stage_node(
            stage="infer",
            log_dir=node,
            config=config,
            rank=0,
        )

    message = str(error.value)
    assert "rm -- " in message
    assert str(done) in message
    assert "carefully remove only the completion marker" in message
    assert "same resolved config" in message
    assert "create a new branch/directory" in message
    assert "verify the path" in message


def test_incomplete_node_can_retry_only_with_same_config(tmp_path):
    node = tmp_path / "infer"
    config = OmegaConf.create({"inference_dir": str(node), "model": {"beam_size": 10}})
    _write_snapshot(node, "infer", config)

    _guard_existing_stage_node(
        stage="infer",
        log_dir=node,
        config=config,
        rank=0,
    )

    changed = OmegaConf.create({"inference_dir": str(node), "model": {"beam_size": 20}})
    with pytest.raises(RuntimeError, match="different config"):
        _guard_existing_stage_node(
            stage="infer",
            log_dir=node,
            config=changed,
            rank=0,
        )


def test_incomplete_training_can_resume_with_ckpt_path(tmp_path):
    node = tmp_path / "train"
    original = OmegaConf.create({"exp_dir": str(node), "fit": {}})
    _write_snapshot(node, "train", original)

    resume = OmegaConf.create(
        {
            "exp_dir": str(node),
            "fit": {"ckpt_path": str(node / "last.ckpt")},
        }
    )
    _guard_existing_stage_node(
        stage="train",
        log_dir=node,
        config=resume,
        rank=0,
    )


def test_completed_training_cannot_be_reopened_even_with_ckpt_path(tmp_path):
    node = tmp_path / "train"
    original = OmegaConf.create({"exp_dir": str(node), "fit": {}})
    _write_snapshot(node, "train", original)
    (node / "train.done").write_text("done\n", encoding="utf-8")

    resume = OmegaConf.create(
        {
            "exp_dir": str(node),
            "fit": {"ckpt_path": str(node / "last.ckpt")},
        }
    )
    with pytest.raises(RuntimeError, match="completed stage node"):
        _guard_existing_stage_node(
            stage="train",
            log_dir=node,
            config=resume,
            rank=0,
        )


def test_completed_upload_can_rerun_only_when_update_is_explicit(tmp_path):
    node = tmp_path / "publication"
    config = OmegaConf.create(
        {
            "pack_model": {"meta_dir": str(node)},
            "upload_model": {"update": true},
        }
    )
    _write_snapshot(node, "upload_model", config)
    (node / "upload_model.done").write_text("done\n", encoding="utf-8")

    _guard_existing_stage_node(
        stage="upload_model",
        log_dir=node,
        config=config,
        rank=0,
    )


def test_completed_upload_without_update_remains_immutable(tmp_path):
    node = tmp_path / "publication"
    config = OmegaConf.create(
        {
            "pack_model": {"meta_dir": str(node)},
            "upload_model": {"update": false},
        }
    )
    _write_snapshot(node, "upload_model", config)
    (node / "upload_model.done").write_text("done\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="completed stage node"):
        _guard_existing_stage_node(
            stage="upload_model",
            log_dir=node,
            config=config,
            rank=0,
        )


def test_completion_marker_is_written_only_after_success(tmp_path):
    node = tmp_path / "measure"
    _mark_stage_complete("measure", node, rank=0)

    assert (node / "measure.done").is_file()


def test_nonzero_rank_rejects_completed_node_to_avoid_ddp_hang(tmp_path):
    node = tmp_path / "train"
    config = OmegaConf.create({"exp_dir": str(node)})
    _write_snapshot(node, "train", config)
    (node / "train.done").write_text("done\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="completed stage node"):
        _guard_existing_stage_node(
            stage="train",
            log_dir=node,
            config=config,
            rank=1,
        )


def test_nonzero_rank_ignores_rank0_snapshot_for_incomplete_first_run(tmp_path):
    node = tmp_path / "train"
    config = OmegaConf.create({"exp_dir": str(node)})
    _write_snapshot(node, "train", config)

    _guard_existing_stage_node(
        stage="train",
        log_dir=node,
        config=config,
        rank=1,
    )
