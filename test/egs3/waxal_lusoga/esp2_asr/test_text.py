"""Unit tests for the tokenizer text guard of the WAXAL Lusoga recipe (dataset/text.py).

The tokenizer may learn only from the clean training split. These tests check
that every other split is refused before any file is read, and that the
normalized text of ``train_clean`` is returned in manifest order.
"""

import pytest

from egs3.waxal_lusoga.esp2_asr.dataset import text

HEADER = (
    "id\tspeaker_id\tduration_s\tparquet_file\trow_index\taudio_sha256"
    "\traw_text\tnorm_text\n"
)


def write_manifest(path, norm_texts):
    """Write a minimal manifest whose rows carry ``norm_texts``."""
    rows = [
        f"sog_{i}\t1\t15.000\tx.parquet\t{i}\t{'0' * 64}\traw {i}\t{t}\n"
        for i, t in enumerate(norm_texts)
    ]
    path.write_text(HEADER + "".join(rows), encoding="utf-8")


@pytest.mark.parametrize(
    "split", ["valid_clean", "test_clean", "test_official", "train"]
)
def test_other_splits_are_refused_before_reading(tmp_path, split):
    # The manifest exists, so the refusal cannot come from a missing file.
    write_manifest(tmp_path / f"{split}.tsv", ["omusaadha"])
    with pytest.raises(ValueError, match="only from 'train_clean'"):
        text.gather_training_text(tmp_path, split=split)


def test_train_clean_text_in_manifest_order(tmp_path):
    write_manifest(tmp_path / "train_clean.tsv", ["ekinhonhi kili", "", "  ", "kino"])
    assert text.gather_training_text(tmp_path) == ["ekinhonhi kili", "kino"]


def test_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        text.gather_training_text(tmp_path)


def test_manifest_without_text(tmp_path):
    write_manifest(tmp_path / "train_clean.tsv", ["", " "])
    with pytest.raises(RuntimeError, match="No transcript text"):
        text.gather_training_text(tmp_path)
