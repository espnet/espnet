from argparse import Namespace

import pytest
from omegaconf import OmegaConf

from espnet3.contract.stages import StageSpec
from espnet3.utils.stages_utils import (
    _guard_existing_stage_node,
    _mark_stage_complete,
    run_stages,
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
            "upload_model": {"update": True},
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
            "upload_model": {"update": False},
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


class _TwoStageSystem:
    """Record which stages a rank runs."""

    stages = (
        StageSpec(name="collect_stats", config="training", log_dir="stats_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
    )

    def __init__(self, root):
        self.ran = []
        config = OmegaConf.create(
            {"stats_dir": str(root / "stats"), "exp_dir": str(root / "exp")}
        )
        self.stage_configs = {"collect_stats": config, "train": config}
        self._default_log_dir = root

    def collect_stats(self):
        self.ran.append("collect_stats")

    def train(self):
        self.ran.append("train")


def test_training_process_launched_by_rank0_skips_finished_stages(
    tmp_path, monkeypatch
):
    """Lightning DDP starts the other ranks from the first requested stage."""
    args = Namespace(dry_run=False, write_requirements=False)
    monkeypatch.setenv("ESPNET3_RUN_START", "0")
    monkeypatch.setattr("espnet3.utils.stages_utils._get_process_rank", lambda: 0)
    run_stages(_TwoStageSystem(tmp_path), ["collect_stats"], args)

    monkeypatch.setattr("espnet3.utils.stages_utils._get_process_rank", lambda: 1)
    child = _TwoStageSystem(tmp_path)
    run_stages(child, ["collect_stats", "train"], args)
    assert child.ran == ["train"]

    # A stage that an earlier run completed is still rejected on every rank.
    monkeypatch.delenv("ESPNET3_RUN_START")
    with pytest.raises(RuntimeError, match="completed stage node"):
        run_stages(_TwoStageSystem(tmp_path), ["collect_stats"], args)


def _guard(node, stage, config, rank=0):
    return _guard_existing_stage_node(
        stage=stage, log_dir=node, config=config, rank=rank
    )


def test_retry_accepts_the_same_directory_and_other_parallel_settings(tmp_path):
    node = tmp_path / "infer"
    saved = {"inference_dir": f"{tmp_path}/./infer", "batch_size": 4}
    _write_snapshot(node, "infer", OmegaConf.create(saved))

    retry = {
        "inference_dir": str(node),
        "batch_size": 4,
        "parallel": {"allow_overwrite_lock": True},
    }
    assert _guard(node, "infer", OmegaConf.create(retry))
    with pytest.raises(RuntimeError, match="different config"):
        _guard(node, "infer", OmegaConf.create({**retry, "batch_size": 1}))


@pytest.mark.parametrize(
    "stage, key",
    [
        ("pack_model", "allow_overwrite"),
        ("upload_model", "update"),
        ("upload_demo", "update"),
    ],
)
def test_completed_publication_stage_reruns_only_on_request(tmp_path, stage, key):
    _mark_stage_complete(stage, tmp_path, rank=0)
    with pytest.raises(RuntimeError, match="completed stage node"):
        _guard(tmp_path, stage, OmegaConf.create({stage: {key: False}}))

    assert _guard(tmp_path, stage, OmegaConf.create({stage: {key: True}}))
    assert not (tmp_path / f"{stage}.done").exists()
