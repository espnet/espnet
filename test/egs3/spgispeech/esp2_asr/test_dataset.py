"""Tests for the SPGISpeech dataset package of the ESP2ASR recipe."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import egs3.spgispeech.esp2_asr.dataset.dataset as dataset_module
from egs3.spgispeech.esp2_asr.dataset import (
    Dataset,
    DatasetBuilder,
    gather_training_text,
)
from egs3.spgispeech.esp2_asr.dataset.builder import SPGISpeechBuilder
from egs3.spgispeech.esp2_asr.dataset.dataset import SPGISpeechDataset, normalize_text
from espnet3.components.data.base_dataset import BaseDataset

_TRAIN_ROWS = [(f"aaaa/{i}.wav", "100", f"Hello, World {i}!") for i in range(10)]
_VAL_ROWS = [("bbbb/0.wav", "100", "This Is The Val, Row.")]


def _write_corpus(recipe_dir: Path) -> None:
    """Write a tiny SPGISpeech source tree under the recipe's default location."""
    source_root = recipe_dir / "download" / "spgispeech"
    source_root.mkdir(parents=True, exist_ok=True)
    for base_split, rows in (("train", _TRAIN_ROWS), ("val", _VAL_ROWS)):
        with (source_root / f"{base_split}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.writer(fh, delimiter="|")
            writer.writerow(["wav_filename", "wav_filesize", "transcript"])
            for wav_filename, wav_filesize, transcript in rows:
                writer.writerow([wav_filename, wav_filesize, transcript])
        audio_dir = source_root / "spgispeech" / base_split
        for wav_filename, *_rest in rows:
            wav_path = audio_dir / wav_filename
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav_path), np.zeros(1600, np.float32), 16000)


def test_package_exports_the_builder_and_dataset():
    """The package exports the contract names with the declared fields."""
    assert DatasetBuilder is SPGISpeechBuilder
    assert Dataset is SPGISpeechDataset
    assert issubclass(SPGISpeechDataset, BaseDataset)
    assert [(f.name, f.kind) for f in SPGISpeechDataset.fields] == [
        ("speech", "audio"),
        ("text", "text"),
    ]


def test_normalize_text_strips_punctuation_and_lowercases():
    """``normalize_text`` matches data_prep.sh's per-token normalization."""
    assert normalize_text("Hello, World!") == "hello world"
    assert normalize_text("  spaced   out  ") == "spaced out"


def test_val_split_reads_the_raw_corpus(tmp_path):
    """The ``val`` split reads a normalized transcript and its audio."""
    _write_corpus(tmp_path)
    val = SPGISpeechDataset(split="val", recipe_dir=tmp_path)
    assert len(val) == 1
    sample = val[0]
    assert set(sample) == {"speech", "text"}
    assert sample["text"] == "this is the val row"
    assert sample["speech"].dtype == np.float32


def test_unnorm_split_keeps_the_raw_transcript(tmp_path):
    """A ``*_unnorm`` split returns the transcript unmodified."""
    _write_corpus(tmp_path)
    val_unnorm = SPGISpeechDataset(split="val_unnorm", recipe_dir=tmp_path)
    assert val_unnorm[0]["text"] == "This Is The Val, Row."


def test_dev_4k_and_train_nodev_split_the_sorted_train_set(tmp_path, monkeypatch):
    """``dev_4k``/``train_nodev`` cut the utt-id *sorted* train set at dev_size.

    dev_size (4000) exceeds a small fixture, which only exercises "every row
    lands in dev_4k" and would not notice a cutoff off by a few rows, or a
    split that forgot to sort by utt_id and instead cut the raw csv order.
    Shrinks dev_size and writes the csv in a shuffled order to catch both.
    """
    monkeypatch.setattr(dataset_module, "_DEV_SIZE", 4)
    source_root = tmp_path / "download" / "spgispeech"
    source_root.mkdir(parents=True)
    shuffled = [_TRAIN_ROWS[i] for i in (3, 1, 4, 0, 2, 9, 7, 5, 8, 6)]
    with (source_root / "train.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="|")
        writer.writerow(["wav_filename", "wav_filesize", "transcript"])
        for wav_filename, wav_filesize, transcript in shuffled:
            writer.writerow([wav_filename, wav_filesize, transcript])
    for wav_filename, *_rest in shuffled:
        wav_path = source_root / "spgispeech" / "train" / wav_filename
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), np.zeros(1600, np.float32), 16000)
    # _is_valid_source_root requires both csvs and both audio dirs to exist;
    # dev_4k/train_nodev never read either.
    (source_root / "val.csv").write_text("wav_filename|wav_filesize|transcript\n")
    (source_root / "spgispeech" / "val").mkdir(parents=True)

    dev_4k = SPGISpeechDataset(split="dev_4k", recipe_dir=tmp_path)
    train_nodev = SPGISpeechDataset(split="train_nodev", recipe_dir=tmp_path)

    assert len(dev_4k) == 4
    assert len(train_nodev) == 6
    dev_ids = {example.utt_id for example in dev_4k._examples}
    nodev_ids = {example.utt_id for example in train_nodev._examples}
    assert dev_ids == {f"aaaa-{i}" for i in range(4)}
    assert nodev_ids == {f"aaaa-{i}" for i in range(4, 10)}


def test_dataset_rejects_unknown_split(tmp_path):
    """An unknown split raises before the corpus is touched."""
    with pytest.raises(ValueError, match="Unknown split"):
        SPGISpeechDataset(split="bogus", recipe_dir=tmp_path)


def test_missing_source_raises_file_not_found(tmp_path, monkeypatch):
    """A recipe directory with no SPGISpeech source raises clearly."""
    # A host that has SPGISPEECH set to a real corpus must not short-circuit
    # the "nothing found" case this test checks.
    monkeypatch.delenv("SPGISPEECH", raising=False)
    with pytest.raises(FileNotFoundError, match="SPGISpeech source not found"):
        SPGISpeechDataset(split="val", recipe_dir=tmp_path)


def test_gather_training_text_reads_the_normalized_train_split(tmp_path):
    """``gather_training_text`` returns normalized text for every train row."""
    _write_corpus(tmp_path)
    texts = gather_training_text(recipe_dir=tmp_path)
    assert len(texts) == 10
    assert texts[0] == "hello world 0"
