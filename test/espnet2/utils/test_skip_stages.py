"""The stage scripts must not join --skip_stages with the stages they add."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = sorted(
    str(path.relative_to(ROOT))
    for path in (ROOT / "egs2").glob("*/*/*.sh")
    if not path.is_symlink() and "skip_stages+=" in path.read_text(encoding="utf-8")
)


def test_scripts_are_found():
    assert "egs2/TEMPLATE/asr1/asr.sh" in SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS)
def test_user_stage_survives_every_addition(script):
    text = (ROOT / script).read_text(encoding="utf-8")
    additions = re.findall(r'^\s*(skip_stages\+="[^"]*")', text, flags=re.M)
    assert len(additions) == text.count("skip_stages+=")
    for addition in additions:
        added = addition.split('"')[1].split()
        # Two additions in a row, as when two --skip_* options are set.
        command = f"skip_stages=77; {addition}; {addition}; echo ${{skip_stages}}"
        result = subprocess.run(
            ["bash", "-c", command], check=True, capture_output=True, text=True
        )
        assert result.stdout.split() == ["77", *added, *added], addition
