from argparse import Namespace

import pytest
from omegaconf import OmegaConf

from espnet3.utils.stages_utils import _guard_existing_stage_node


def _args(allow=False):
    return Namespace(allow_stage_overwrite=allow)


def test_existing_inference_node_is_protected_by_default(tmp_path):
    node = tmp_path / "infer"
    node.mkdir()
    (node / "infer.yaml").write_text("inference_dir: infer\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        _guard_existing_stage_node(
            stage="infer",
            log_dir=node,
            config=OmegaConf.create({"inference_dir": str(node)}),
            args=_args(),
            rank=0,
        )


def test_explicit_overwrite_flag_allows_existing_stage_node(tmp_path):
    node = tmp_path / "infer"
    node.mkdir()
    (node / "infer.yaml").write_text("inference_dir: infer\n", encoding="utf-8")

    _guard_existing_stage_node(
        stage="infer",
        log_dir=node,
        config=OmegaConf.create({"inference_dir": str(node)}),
        args=_args(allow=True),
        rank=0,
    )


def test_training_resume_reuses_existing_node_only_with_ckpt_path(tmp_path):
    node = tmp_path / "train"
    node.mkdir()
    (node / "train.yaml").write_text("exp_dir: train\n", encoding="utf-8")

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
        args=_args(),
        rank=0,
    )


def test_training_restart_into_existing_node_is_rejected(tmp_path):
    node = tmp_path / "train"
    node.mkdir()
    (node / "train.yaml").write_text("exp_dir: train\n", encoding="utf-8")

    fresh = OmegaConf.create({"exp_dir": str(node), "fit": {}})
    with pytest.raises(RuntimeError, match="fit.ckpt_path"):
        _guard_existing_stage_node(
            stage="train",
            log_dir=node,
            config=fresh,
            args=_args(),
            rank=0,
        )


def test_nonzero_rank_does_not_treat_rank0_snapshot_as_preexisting_run(tmp_path):
    node = tmp_path / "train"
    node.mkdir()
    (node / "train.yaml").write_text("exp_dir: train\n", encoding="utf-8")

    _guard_existing_stage_node(
        stage="train",
        log_dir=node,
        config=OmegaConf.create({"exp_dir": str(node)}),
        args=_args(),
        rank=1,
    )
