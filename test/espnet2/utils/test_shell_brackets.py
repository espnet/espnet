"""Shell tests such as [ "${x}" == "y"] are always false: "]" needs a space."""

import re
import subprocess
from pathlib import Path

import pytest

EGS2 = Path(__file__).resolve().parents[3] / "egs2"


def test_closing_bracket_follows_a_space():
    pattern = re.compile(r'^\s*(?:el)?if \[ [^\]]*"\]', flags=re.M)
    scripts = [*EGS2.glob("*/*/*.sh"), *EGS2.glob("*/*/local/*.sh")]
    assert len(scripts) > 100
    bad = [
        f"{path.relative_to(EGS2)}: {match.group().strip()}"
        for path in scripts
        if not path.is_symlink()
        for match in pattern.finditer(path.read_text(encoding="utf-8"))
    ]
    assert bad == []


@pytest.mark.parametrize("choice, expected", [("codec", "codec"), ("ssl", "ssl")])
def test_asr2_stage6_keeps_the_codec_data(tmp_path, choice, expected):
    """An earlier ssl run in the same dump must not overwrite the codec data."""
    text = (EGS2 / "TEMPLATE/asr2/asr2.sh").read_text(encoding="utf-8")
    start = text.index("if [ ${stage} -le 6 ]")
    stage6 = text[start : text.index("if [ ${stage} -le 7 ]")]
    for root, content in (("raw", "codec"), ("extracted/wavlm/layer21", "ssl")):
        (tmp_path / root / "train").mkdir(parents=True)
        (tmp_path / root / "train/text.src").write_text(f"utt {content}\n")
    setup = f"""
set -euo pipefail
log() {{ :; }}
stage=6 stop_stage=6 skip_stages= skip_train=false eval_valid_set=false
train_set=train valid_set= test_sets= feats_type=raw layer=21
tokenization_choice={choice} kmeans_feature_type=wavlm utt_extra_files=text.src
data_extract=extracted data_feats=raw lm_train_text=raw/train/text.src
"""
    subprocess.run(["bash", "-c", setup + stage6], check=True, cwd=tmp_path)
    assert (tmp_path / "raw/train/text.src").read_text() == f"utt {expected}\n"
    assert (tmp_path / "raw/lm_train.txt").read_text().split()[-1] == expected
