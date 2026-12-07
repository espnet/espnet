"""Tests for `espnet3.bin.speechlm.train`."""

from unittest.mock import patch

import pytest
import torch
import yaml

from espnet3.bin.speechlm.train import get_parser, record_token_layout, run


def test_train_parser_accepts_kebab_and_snake_local_rank():
    for flag in ("--local-rank", "--local_rank"):
        args = get_parser().parse_args(
            ["--train-config", "t.yaml", "--stats-dir", "s", flag, "3"]
        )
        assert args.local_rank == 3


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
