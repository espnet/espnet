"""The v1 meeting preps (shared with this recipe by symlinks) start from both
recipes: vad_data_utils.py finds categories.py in frontia_vad_v2/diar1/local/v2.

python3 -m pytest local/v2/test_v1_preps_import.py
"""

import subprocess
import sys
from pathlib import Path

import pytest

EGS2 = Path(__file__).resolve().parents[4]
PREPS = ("prep_ami.py", "prep_icsi.py", "prep_chime6.py", "prep_notsofar.py")


@pytest.mark.parametrize("recipe", ["frontia_vad_v1", "frontia_vad_v2"])
@pytest.mark.parametrize("prep", PREPS)
def test_prep_starts(recipe, prep):
    r = subprocess.run(
        [sys.executable, f"local/{prep}", "--help"],
        cwd=EGS2 / recipe / "diar1",
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
