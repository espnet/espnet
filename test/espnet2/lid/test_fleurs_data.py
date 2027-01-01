"""Test auxiliary language labels in the FLEURS ASR recipe."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "egs2/fleurs/asr1"


def test_data_script_is_executable():
    assert os.access(RECIPE / "local/data.sh", os.X_OK)


def test_stage_two_creates_lid_files(tmp_path: Path) -> None:
    recipe = tmp_path / "egs2/fleurs/asr1"
    data = recipe / "dump/raw/train_all"
    data.mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/extra_path.sh").symlink_to(ROOT / "tools/extra_path.sh")
    for name in ("local", "utils", "cmd.sh", "db.sh", "path.sh"):
        (recipe / name).symlink_to(RECIPE / name)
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
