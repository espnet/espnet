"""Test language identification scoring in the FLEURS ASR recipe."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "egs2/fleurs/asr1/local/score_lang_id.py"


def test_empty_hypothesis_counts_as_incorrect(tmp_path):
    folder = tmp_path / "decode_asr" / "dev"
    folder.mkdir(parents=True)
    first = "1-dir-ko_kr-audio-dev-1.wav"
    second = "2-dir-ko_kr-audio-dev-2.wav"
    (folder / "text").write_text(f"{first} [KO_KR] 안녕\n{second} \n", encoding="utf-8")

    output = subprocess.check_output(
        [sys.executable, SCRIPT, "--exp_folder", tmp_path], text=True
    )

    assert "Accuracy 0.5000 (1/2)" in output
    assert (folder / "lang_id_refs.tsv").read_text(encoding="utf-8") == (
        "utt_id\tref_lid\thyp_lid\n"
        f"{first}\t[KO_KR]\t[KO_KR]\n"
        f"{second}\t[KO_KR]\t\n"
    )
