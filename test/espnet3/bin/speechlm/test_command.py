"""Tests for the `espnet3 speechlm` CLI command registration and lazy dispatch."""

import json
import subprocess
import sys

import pytest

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


def test_speechlm_prepare_dataset_json_end_to_end(tmp_path):
    """Run `espnet3 speechlm prepare-dataset-json` via the top-level CLI."""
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
            "--output_json",
            str(out_json),
        ]
    )
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["samples"] == ["u1", "u2"]
    assert payload["data_entry"][0]["name"] == "dialogue"
    assert payload["data_entry"][0]["reader"] == "dialogue"
