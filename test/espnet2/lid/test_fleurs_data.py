"""Test auxiliary language labels in the FLEURS ASR recipe."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "egs2/fleurs/asr1"


def _link_recipe(tmp_path: Path) -> Path:
    """Create a recipe directory that links to the scripts under test."""
    recipe = tmp_path / "egs2/fleurs/asr1"
    recipe.mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/extra_path.sh").symlink_to(ROOT / "tools/extra_path.sh")
    for name in ("local", "utils", "cmd.sh", "db.sh", "path.sh"):
        (recipe / name).symlink_to(RECIPE / name)
    return recipe


@pytest.mark.parametrize("script", ["data.sh", "data_prep.pl", "score.sh"])
def test_local_scripts_are_executable(script):
    assert os.access(RECIPE / "local" / script, os.X_OK)


def test_run_sh_inference_config_exists():
    run_sh = (RECIPE / "run.sh").read_text(encoding="utf-8")
    config = re.search(r"^inference_config=(\S+)$", run_sh, re.MULTILINE).group(1)
    assert (RECIPE / config).is_file()


def test_score_sh_succeeds_without_language_id(tmp_path):
    subprocess.run(
        ["bash", RECIPE / "local/score.sh", "--score_lang_id", "false", "exp"],
        cwd=_link_recipe(tmp_path),
        check=True,
    )


def test_stage_two_creates_lid_files(tmp_path: Path) -> None:
    recipe = _link_recipe(tmp_path)
    data = recipe / "dump/raw/train_all"
    data.mkdir(parents=True)
    (data / "text").write_text("utt1 [KO_KR] 안녕 세상\n", encoding="utf-8")

    subprocess.run(
        [
            "bash",
            "local/data.sh",
            "--stage",
            "2",
            "--lang",
            "all",
            "--asr_data_dir",
            data,
        ],
        cwd=recipe,
        check=True,
    )

    assert (data / "lid_utt").read_text().strip() == "utt1 [KO_KR]"
    assert (data / "lid_tok").read_text().strip() == "utt1 [KO_KR] [KO_KR] [KO_KR]"


def test_lang_id_scoring_covers_decode_lid(tmp_path):
    decode_dir = tmp_path / "exp" / "decode_lid_asr_model_valid.acc.ave" / "test_all"
    decode_dir.mkdir(parents=True)
    (decode_dir / "text").write_text(
        "1-downloads-fleurs-ko_kr-audio-test-10 [KO_KR] A\n"
        "2-downloads-fleurs-ja_jp-audio-test-11 [KO_KR] B\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(RECIPE / "local" / "score_lang_id.py"),
            "--exp_folder",
            str(tmp_path / "exp"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Accuracy 0.5000 (1/2)" in result.stdout


def test_asr_sh_passes_auxiliary_labels_for_training_and_validation(tmp_path):
    recipe = _link_recipe(tmp_path)
    for name in ("asr.sh", "conf", "pyscripts", "scripts", "steps"):
        (recipe / name).symlink_to(RECIPE / name)
    for name in ("train", "valid"):
        data_dir = recipe / "dump" / "raw" / name
        data_dir.mkdir(parents=True)
        (data_dir / "feats_type").write_text("raw\n", encoding="utf-8")

    # Print the training command instead of running it.
    python = tmp_path / "print_args.sh"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    command = "bash asr.sh --stage 11 --stop_stage 11 --train_set train".split()
    command += "--valid_set valid --test_sets test --token_type char".split()
    command += ["--use_lm", "false", "--lang", "all", "--python", str(python)]
    command += ["--lm_train_text", "text", "--auxiliary_data_tags", "lid_utt "]
    result = subprocess.run(
        command, cwd=recipe, check=True, capture_output=True, text=True
    )

    args = result.stdout.splitlines()
    for split, name in (("train", "train"), ("valid", "valid")):
        option = f"--{split}_data_path_and_name_and_type"
        values = [args[i + 1] for i, arg in enumerate(args) if arg == option]
        assert f"dump/raw/{name}/lid_utt,lid_utt,text" in values
        assert sum(value.split(",")[1] == "text" for value in values) == 1
