"""Test language identification scoring in the open_li52 and open_li110 ASR recipes."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TOP_LEVEL_UTILS = (REPO_ROOT / "utils").resolve()

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Recipes use POSIX scripts")


def build_clean_env(tmp_path: Path) -> dict[str, str]:
    """Return an environment where only the recipe path reaches score_lang_id.py."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    python_shim = bin_dir / "python3"
    python_shim.write_text(
        f'#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} "$@"\n',
        encoding="utf-8",
    )
    python_shim.chmod(0o755)
    # A bare score_lang_id.py call fails even if the inherited PATH has a working copy.
    bare_helper = bin_dir / "score_lang_id.py"
    bare_helper.write_text(
        "#!/usr/bin/env bash\necho 'bare score_lang_id.py call' >&2\nexit 127\n",
        encoding="utf-8",
    )
    bare_helper.chmod(0o755)
    filtered_path = [
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and Path(entry).resolve() != TOP_LEVEL_UTILS
    ]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(bin_dir), *filtered_path])
    return env


def write_dataset(
    dump_dir: Path,
    exp_dir: Path,
    dataset: str,
    ref_text: str,
    utt2spk: str,
    hyp_text: str | None,
) -> None:
    """Create reference dump files and optional decode hypothesis text."""
    raw_dir = dump_dir / "raw" / dataset
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "text").write_text(ref_text, encoding="utf-8")
    (raw_dir / "utt2spk").write_text(utt2spk, encoding="utf-8")
    decode_dir = exp_dir / "decode_asr" / dataset
    decode_dir.mkdir(parents=True, exist_ok=True)
    if hyp_text is not None:
        (decode_dir / "text").write_text(hyp_text, encoding="utf-8")


@pytest.mark.parametrize("recipe", ["open_li52", "open_li110"])
def test_open_li_score_writes_accuracy_without_utils_on_path(
    tmp_path: Path,
    recipe: str,
) -> None:
    recipe_dir = REPO_ROOT / "egs2" / recipe / "asr1"
    dump_dir = tmp_path / "dump"
    exp_dir = tmp_path / "exp"
    write_dataset(
        dump_dir=dump_dir,
        exp_dir=exp_dir,
        dataset="test",
        ref_text="utt1 [EN] hello\nutt2 [FR] bonjour\nutt3 [DE] hallo\n",
        utt2spk="utt1 spk1\nutt2 spk2\nutt3 spk3\n",
        hyp_text="utt1 [EN] hello\nutt2 [DE] bonjour\nutt3 [DE] hallo\n",
    )
    env = build_clean_env(tmp_path)

    completed = subprocess.run(
        ["bash", "local/score.sh", "--dump_dir", str(dump_dir), str(exp_dir)],
        cwd=recipe_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    score_dir = exp_dir / "decode_asr" / "test" / "score_lang_id"
    assert completed.returncode == 0, (
        f"local/score.sh failed for {recipe} (exit {completed.returncode}): "
        f"{completed.stderr}"
    )
    assert (score_dir / "result.txt").read_text(encoding="utf-8") == (
        "Language Identification Scoring: Accuracy 0.6667 (2/3)"
    ), "result.txt must report the expected language ID accuracy"
    assert (score_dir / "ref.trn").read_text(encoding="utf-8") == (
        "utt1 [EN]\t(spk1-utt1)\nutt2 [FR]\t(spk2-utt2)\nutt3 [DE]\t(spk3-utt3)\n"
    ), "ref.trn must contain extracted language IDs and speaker-utterance tags"
    assert (score_dir / "hyp.trn").read_text(encoding="utf-8") == (
        "utt1 [EN]\t(spk1-utt1)\nutt2 [DE]\t(spk2-utt2)\nutt3 [DE]\t(spk3-utt3)\n"
    ), "hyp.trn must contain extracted hypothesis language IDs"


@pytest.mark.parametrize("recipe", ["open_li52", "open_li110"])
def test_open_li_score_skips_dataset_without_hypothesis_text(
    tmp_path: Path,
    recipe: str,
) -> None:
    recipe_dir = REPO_ROOT / "egs2" / recipe / "asr1"
    dump_dir = tmp_path / "dump"
    exp_dir = tmp_path / "exp"
    write_dataset(
        dump_dir=dump_dir,
        exp_dir=exp_dir,
        dataset="missing",
        ref_text="utt1 [EN] hello\n",
        utt2spk="utt1 spk1\n",
        hyp_text=None,
    )
    write_dataset(
        dump_dir=dump_dir,
        exp_dir=exp_dir,
        dataset="test",
        ref_text="utt1 [EN] hello\n",
        utt2spk="utt1 spk1\n",
        hyp_text="utt1 [EN] hello\n",
    )
    env = build_clean_env(tmp_path)

    completed = subprocess.run(
        ["bash", "local/score.sh", "--dump_dir", str(dump_dir), str(exp_dir)],
        cwd=recipe_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    missing_result = exp_dir / "decode_asr" / "missing" / "score_lang_id" / "result.txt"
    scored_result = exp_dir / "decode_asr" / "test" / "score_lang_id" / "result.txt"
    assert completed.returncode == 0, (
        f"local/score.sh failed for {recipe} (exit {completed.returncode}): "
        f"{completed.stderr}"
    )
    assert (
        not missing_result.exists()
    ), "datasets without hypothesis text must be skipped"
    assert scored_result.read_text(encoding="utf-8") == (
        "Language Identification Scoring: Accuracy 1.0000 (1/1)"
    ), "present datasets must still be scored after skipping missing ones"
