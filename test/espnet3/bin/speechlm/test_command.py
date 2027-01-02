"""Tests for the `espnet3 speechlm` CLI command registration and dispatch."""

import json
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.distributed.checkpoint as dcp

from espnet3.bin.main import main


def test_speechlm_help_is_lazy():
    """`espnet3 speechlm --help` and subcommand `--help` avoid heavy imports."""
    import os
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[4])
    script = "\n".join(
        [
            "import sys",
            "from espnet3.bin.main import main",
            "try:",
            "    main(['speechlm', '--help'])",
            "except SystemExit as exc:",
            "    assert exc.code == 0",
            "heavy = (",
            "    {'torch', 'transformers', 'wandb', 'lhotse', 'duckdb'}",
            "    & set(sys.modules)",
            ")",
            "assert not heavy, f'Unexpected heavy imports: {sorted(heavy)}'",
        ]
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_root
    )
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


@pytest.mark.parametrize(
    "subcommand",
    [
        "train",
        "inference",
        "export-checkpoint",
        "prepare-length-stats",
        "prepare-audio-lhotse",
        "prepare-dataset-json",
    ],
)
def test_speechlm_subcommand_help_exits_zero(subcommand):
    with pytest.raises(SystemExit) as exc:
        main(["speechlm", subcommand, "--help"])
    assert exc.value.code == 0


def test_speechlm_missing_subcommand_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["speechlm"])
    assert exc.value.code != 0


def test_speechlm_prepare_dataset_json_dispatch(tmp_path, capsys):
    """Dispatch `espnet3 speechlm prepare-dataset-json` (normal and error)."""
    dialogue_path = tmp_path / "dialogues.jsonl"
    dialogue_path.write_text(
        json.dumps({"example_id": "u2", "messages": [["user", "text", "hi"]]})
        + "\n"
        + json.dumps({"example_id": "u1", "messages": [["user", "text", "yo"]]})
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "dataset.json"
    code = main(
        [
            "speechlm",
            "prepare-dataset-json",
            "--triplets",
            f"dialogue,{dialogue_path},dialogue",
            "--output-json",
            str(out_json),
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["samples"] == ["u1", "u2"]
    assert payload["data_entry"][0]["name"] == "dialogue"
    assert payload["data_entry"][0]["reader"] == "dialogue"

    err_code = main(
        [
            "speechlm",
            "prepare-dataset-json",
            "--triplets",
            "bad_triplet",
            "--output-json",
            str(tmp_path / "bad.json"),
        ]
    )
    assert err_code == 1
    assert "Invalid triplet format" in capsys.readouterr().err


def test_speechlm_prepare_audio_lhotse_dispatch(tmp_path, capsys):
    """Dispatch `espnet3 speechlm prepare-audio-lhotse` (normal and error)."""
    pytest.importorskip("lhotse")
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.zeros(8000, dtype=np.float32), 16000)

    wav_scp = tmp_path / "wav.scp"
    wav_scp.write_text(f"rec1 {wav_path}\n", encoding="utf-8")
    out_dir = tmp_path / "lhotse_out"

    code = main(
        [
            "speechlm",
            "prepare-audio-lhotse",
            "--wav-scp",
            str(wav_scp),
            "--output-dir",
            str(out_dir),
            "--num-jobs",
            "1",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0
    assert (out_dir / "cuts.jsonl.gz").is_file()
    assert (out_dir / "recordings.jsonl.gz").is_file()

    empty_scp = tmp_path / "empty.scp"
    empty_scp.write_text("", encoding="utf-8")
    err_code = main(
        [
            "speechlm",
            "prepare-audio-lhotse",
            "--wav-scp",
            str(empty_scp),
            "--output-dir",
            str(tmp_path / "lhotse_err"),
            "--num-jobs",
            "1",
        ]
    )
    assert err_code == 1
    assert "No valid recordings found" in capsys.readouterr().err


def test_speechlm_export_checkpoint_dispatch(tmp_path, capsys):
    """Dispatch `espnet3 speechlm export-checkpoint` (normal and error)."""
    ckpt_dir = tmp_path / "step_1"
    dcp.save(
        {"model": {"weight": torch.ones(2, 2, dtype=torch.float32)}},
        checkpoint_id=ckpt_dir,
        no_dist=True,
    )
    out_pt = tmp_path / "model.pt"
    code = main(
        [
            "speechlm",
            "export-checkpoint",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output",
            str(out_pt),
        ]
    )
    assert code == 0
    assert out_pt.is_file()

    err_code = main(
        [
            "speechlm",
            "export-checkpoint",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output",
            str(out_pt),
        ]
    )
    assert err_code == 1
    assert "already exists" in capsys.readouterr().err


def test_speechlm_prepare_length_stats_dispatch(tmp_path, capsys):
    """Dispatch `espnet3 speechlm prepare-length-stats` (normal and error)."""
    cfg = tmp_path / "train.yaml"
    cfg.write_text("job_type: speechlm\n", encoding="utf-8")
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("{}", encoding="utf-8")
    b.write_text("{}", encoding="utf-8")

    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    existing = stats_dir / "stats_dialogue_demo.jsonl"
    existing.write_text('{"u1": 10}\n', encoding="utf-8")

    code = main(
        [
            "speechlm",
            "prepare-length-stats",
            "--train-config",
            str(cfg),
            "--output-dir",
            str(stats_dir),
            "--train-unregistered-specifier",
            f"dialogue:demo:{a}",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0

    err_code = main(
        [
            "speechlm",
            "prepare-length-stats",
            "--train-config",
            str(cfg),
            "--output-dir",
            str(stats_dir),
            "--train-unregistered-specifier",
            f"dialogue:same:{a}",
            "--valid-unregistered-specifier",
            f"dialogue:same:{b}",
        ]
    )
    assert err_code == 1
    assert "Conflicting SpeechLM datasets" in capsys.readouterr().err


def test_speechlm_inference_dispatch(tmp_path, capsys):
    """Dispatch `espnet3 speechlm inference` (normal mocked launch and errors)."""

    class _FakeProcess:
        def __init__(self, target, args):
            self.target = target
            self.args = args
            self.exitcode = 0

        def start(self):
            pass

        def join(self):
            pass

    common = [
        "speechlm",
        "inference",
        "--train-config",
        str(tmp_path / "train.yaml"),
        "--inference-config",
        str(tmp_path / "infer.yaml"),
        "--model-checkpoint",
        str(tmp_path / "model.pt"),
        "--output-dir",
        str(tmp_path / "infer_out"),
        "--test-unregistered-specifier",
        f"dialogue:valid:{tmp_path / 'valid.json'}",
    ]
    with (
        patch(
            "espnet3.bin.speechlm.inference.torch.cuda.is_available",
            return_value=True,
        ),
        patch("espnet3.bin.speechlm.inference.mp.set_start_method"),
        patch("espnet3.bin.speechlm.inference.mp.Process", _FakeProcess),
    ):
        assert main(common) == 0

    assert main([*common, "--num-workers", "0"]) == 1
    assert "must be positive" in capsys.readouterr().err


def test_speechlm_train_dispatch(tmp_path, capsys):
    """Dispatch `espnet3 speechlm train` (normal dispatch and validation error)."""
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
    base_cmd = [
        "speechlm",
        "train",
        "--train-config",
        str(cfg),
        "--output-dir",
        str(tmp_path / "exp"),
        "--stats-dir",
        str(tmp_path / "stats"),
    ]
    seen = []
    with patch(
        "espnet3.bin.speechlm.train.run",
        side_effect=lambda args: (seen.append(args), 0)[1],
    ):
        assert main([*base_cmd, "--local-rank", "0"]) == 0
        assert main([*base_cmd, "--local_rank", "1"]) == 0
    assert [a.local_rank for a in seen] == [0, 1]

    assert main(base_cmd) == 1
    assert "pp_degree=1" in capsys.readouterr().err
