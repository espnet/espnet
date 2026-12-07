"""Tests for `espnet3.bin.speechlm.train`."""

import random
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import yaml

from espnet3.bin.speechlm import train as train_mod
from espnet3.bin.speechlm.train import (
    get_parser,
    main,
    record_token_layout,
    run,
    set_seed,
)


def test_train_parser_accepts_kebab_and_snake_local_rank():
    for flag in ("--local-rank", "--local_rank"):
        args = get_parser().parse_args(
            ["--train-config", "t.yaml", "--stats-dir", "s", flag, "3"]
        )
        assert args.local_rank == 3


def test_set_seed_reproduces_python_numpy_and_torch():
    set_seed(42)
    t1, n1, r1 = torch.rand(4), np.random.rand(4), random.random()
    set_seed(42)
    t2, n2, r2 = torch.rand(4), np.random.rand(4), random.random()
    assert torch.equal(t1, t2)
    assert np.array_equal(n1, n2)
    assert r1 == r2


def test_record_token_layout_preserves_multimodal_io_order_and_is_idempotent(tmp_path):
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(
        "multimodal_io:\n  text: {}\n  discrete_audio: {}\n  continuous_audio: {}\n",
        encoding="utf-8",
    )
    record_token_layout(cfg_path, {"text": [(0, 100)], "discrete_audio": [(100, 200)]})
    saved = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert list(saved["multimodal_io"]) == [
        "text",
        "discrete_audio",
        "continuous_audio",
    ]
    assert saved["vocab_intervals"] == {
        "text": [[0, 100]],
        "discrete_audio": [[100, 200]],
    }
    # Second call leaves the first recorded layout intact.
    record_token_layout(cfg_path, {"text": [(0, 999)]})
    saved_again = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert saved_again["vocab_intervals"]["text"] == [[0, 100]]


def test_lora_requires_single_stage_titan(tmp_path):
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        "job_type: speechlm\n"
        "trainer:\n"
        "  type: titan\n"
        "  lora:\n"
        "    rank: 8\n"
        "  titan_config:\n"
        "    pp_degree: 2\n",
        encoding="utf-8",
    )
    args = get_parser().parse_args(
        [
            "--train-config",
            str(cfg),
            "--output-dir",
            str(tmp_path / "exp"),
            "--stats-dir",
            str(tmp_path / "stats"),
        ]
    )
    with pytest.raises(ValueError, match="pp_degree=1"):
        run(args)


@pytest.mark.parametrize("pp_degree", [1, 2])
def test_resume_checks_vocab_intervals_for_single_and_pipeline_parallel(
    tmp_path, pp_degree
):
    """Both pp_degree=1 and pp_degree>1 must reject mismatched vocab_intervals."""
    exp_dir = tmp_path / "exp"
    step_dir = exp_dir / "checkpoints" / "step_5"
    if pp_degree == 1:
        step_dir.mkdir(parents=True)
        (step_dir / ".metadata").touch()
    else:
        for rank in range(pp_degree):
            stage = step_dir / f"pp_{rank:02d}_{pp_degree:02d}"
            stage.mkdir(parents=True)
            (stage / ".metadata").touch()

    (exp_dir / "train.yaml").write_text(
        yaml.safe_dump(
            {
                "job_type": "speechlm",
                "trainer": {"type": "titan", "titan_config": {"pp_degree": pp_degree}},
                "vocab_intervals": {"text": [[0, 100]]},
            }
        ),
        encoding="utf-8",
    )
    new_cfg = tmp_path / "new_train.yaml"
    new_cfg.write_text(
        yaml.safe_dump(
            {
                "job_type": "speechlm",
                "trainer": {"type": "titan", "titan_config": {"pp_degree": pp_degree}},
                "vocab_intervals": {"text": [[0, 200]]},
            }
        ),
        encoding="utf-8",
    )
    args = get_parser().parse_args(
        [
            "--train-config",
            str(new_cfg),
            "--output-dir",
            str(exp_dir),
            "--stats-dir",
            str(tmp_path / "stats"),
            "--local-rank",
            "0",
        ]
    )

    with (
        patch.object(torch.cuda, "set_device"),
        patch.object(torch.cuda, "manual_seed"),
        patch.object(torch.cuda, "manual_seed_all"),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=pp_degree),
        patch("torch.tensor", return_value=torch.zeros(1, dtype=torch.long)),
        patch("torch.distributed.broadcast"),
        patch("torch.distributed.broadcast_object_list"),
    ):
        with pytest.raises(ValueError, match="token layout differs"):
            run(args)


def _base_train_cfg(trainer_section):
    return {
        "job_type": "speechlm",
        "seed": 7,
        "trainer": trainer_section,
        "data_loading": {
            "batchfy_method": "pack",
            "batch_size": 16,
            "num_workers": 0,
        },
    }


def _common_run_patches(rank=0):
    job_instance = MagicMock()
    job_instance.vocab_meta = {"vocab_intervals": {"text": [(0, 10)]}}
    job_cls = MagicMock(return_value=job_instance)
    return [
        patch.object(torch.cuda, "set_device"),
        patch.object(torch.cuda, "manual_seed"),
        patch.object(torch.cuda, "manual_seed_all"),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=rank),
        patch("torch.distributed.get_world_size", return_value=2 if rank else 1),
        patch("torch.distributed.broadcast"),
        patch("torch.distributed.broadcast_object_list"),
        patch(
            "torch.tensor",
            side_effect=lambda data, **kw: MagicMock(
                item=lambda: data[0] if isinstance(data, list) else data
            ),
        ),
        patch.object(train_mod, "DataIteratorFactory", MagicMock()),
        patch.object(train_mod, "_all_job_types", {"speechlm": job_cls}),
        patch.object(train_mod.wandb, "init"),
        patch.object(train_mod.wandb, "finish"),
    ]


@pytest.mark.parametrize("trainer_kind", ["deepspeed", "titan", "titan_pp", "invalid"])
def test_main_trainer_dispatch_and_validation(tmp_path, trainer_kind):
    cfg_path = tmp_path / "train.yaml"
    out_dir = tmp_path / f"exp_{trainer_kind}"
    if trainer_kind == "deepspeed":
        cfg = _base_train_cfg({"type": "deepspeed", "max_step": 1})
    elif trainer_kind == "titan":
        cfg = _base_train_cfg({"type": "titan", "max_step": 1, "titan_config": {}})
    elif trainer_kind == "titan_pp":
        cfg = _base_train_cfg(
            {"type": "titan", "max_step": 1, "titan_config": {"pp_degree": 2}}
        )
    else:
        cfg = _base_train_cfg({"type": "unknown", "max_step": 1})
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    argv = [
        "--train-config",
        str(cfg_path),
        "--output-dir",
        str(out_dir),
        "--stats-dir",
        str(tmp_path / "stats"),
        "--train-unregistered-specifier",
        "text_only:train:train.json",
        "--valid-unregistered-specifier",
        "text_only:dev:dev.json",
        "--valid-registered-specifier",
        "text_only:reg_dev",
        "--wandb-mode",
        "disabled",
    ]

    ds_cls, titan_cls, titan_pp_cls = MagicMock(), MagicMock(), MagicMock()
    fake_pd = MagicMock(pp_enabled=(trainer_kind == "titan_pp"))
    fake_dp_mesh = MagicMock()
    fake_dp_mesh.get_local_rank.return_value = 0
    fake_dp_mesh.size.return_value = 1
    fake_pd.get_optional_mesh.return_value = fake_dp_mesh

    modules_patch = {
        "deepspeed": MagicMock(init_distributed=MagicMock()),
        "espnet3.systems.speechlm.src.trainer.deepspeed_trainer": MagicMock(
            DeepSpeedTrainer=ds_cls
        ),
        "espnet3.systems.speechlm.src.trainer.titan_trainer": MagicMock(
            TitanTrainer=titan_cls
        ),
        "espnet3.systems.speechlm.src.trainer.titan_trainer_pp": MagicMock(
            TitanPPTrainer=titan_pp_cls
        ),
        "espnet3.systems.speechlm.src.model.speechlm.parallel_utils": MagicMock(
            init_parallel_dims=MagicMock(return_value=(fake_pd, 0, 0))
        ),
    }

    patches = _common_run_patches(rank=0)
    with patch.dict(sys.modules, modules_patch):
        for p in patches:
            p.start()
        try:
            if trainer_kind == "invalid":
                with pytest.raises(ValueError, match="Unknown trainer type"):
                    main(argv)
            else:
                assert main(argv) == 0
        finally:
            for p in patches:
                p.stop()

    if trainer_kind == "deepspeed":
        ds_cls.assert_called_once()
        ds_cls.return_value.run.assert_called_once()
        assert (out_dir / "train.yaml").is_file()
    elif trainer_kind == "titan":
        titan_cls.assert_called_once()
        titan_cls.return_value.run.assert_called_once()
        assert (out_dir / "train.yaml").is_file()
    elif trainer_kind == "titan_pp":
        titan_pp_cls.assert_called_once()
        titan_pp_cls.return_value.run.assert_called_once()


def test_resume_rejects_mismatched_lora_config(tmp_path):
    exp_dir = tmp_path / "exp"
    step_dir = exp_dir / "checkpoints" / "step_5"
    step_dir.mkdir(parents=True)
    (step_dir / ".metadata").touch()
    (exp_dir / "train.yaml").write_text(
        yaml.safe_dump(
            {
                "job_type": "speechlm",
                "trainer": {"type": "titan", "lora": {"rank": 8}},
            }
        ),
        encoding="utf-8",
    )
    new_cfg = tmp_path / "new.yaml"
    new_cfg.write_text(
        yaml.safe_dump(
            {
                "job_type": "speechlm",
                "trainer": {"type": "titan", "lora": {"rank": 16}},
            }
        ),
        encoding="utf-8",
    )
    args = get_parser().parse_args(
        [
            "--train-config",
            str(new_cfg),
            "--output-dir",
            str(exp_dir),
            "--stats-dir",
            str(tmp_path / "stats"),
            "--local-rank",
            "0",
        ]
    )
    patches = _common_run_patches(rank=0)
    for p in patches:
        p.start()
    try:
        with pytest.raises(ValueError, match="LoRA configuration differs"):
            run(args)
    finally:
        for p in patches:
            p.stop()
