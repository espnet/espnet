"""Unit tests for the ESC-50 recipe's Dataset implementation.

Builds a tiny manifest directly (bypassing ESC50Builder.build()) so these
tests stay independent of audio conversion/ffmpeg; test_builder.py covers
build() itself.
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.esc50.esp2_cls.dataset import Dataset, DatasetBuilder
from egs3.esc50.esp2_cls.dataset.builder import resolve_data_root
from egs3.esc50.esp2_cls.dataset.dataset import ESC50Dataset
from espnet3.components.data.base_dataset import BaseDataset


def test_package_exports_the_builder_and_dataset():
    """The package exports the contract names with the declared fields."""
    assert DatasetBuilder.__name__ == "ESC50Builder"
    assert Dataset is ESC50Dataset
    assert issubclass(ESC50Dataset, BaseDataset)
    assert [(f.name, f.kind) for f in ESC50Dataset.fields] == [
        ("speech", "audio"),
        ("label", "text"),
    ]


def _write_split_manifests(recipe_dir: Path, fold: str = "1") -> None:
    """Write one row per split directly under the filtered manifest paths.

    ESC50Dataset reads ``dataset.split_manifest_paths`` (the *filtered*
    manifests for train/valid, the unfiltered one for test), which is a
    distinct set of paths from the ones ``is_built()`` checks
    (``builder.manifest_paths``, always unfiltered). Both are written here so
    a dataset constructed against a "built" recipe actually finds its data.
    """
    data_root = resolve_data_root(recipe_dir)
    wav_dir = recipe_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split = {
        "train": [("utt_train", "class_a"), ("utt_train2", "class_b")],
        "valid": [("utt_valid", "class_a")],
        "test": [("utt_test", "class_b")],
    }
    for split, rows in rows_by_split.items():
        for utt_id, _label in rows:
            sf.write(str(wav_dir / f"{utt_id}.wav"), np.zeros(1600, np.float32), 16000)

    # is_built() checks the unfiltered manifest_paths.
    unfiltered = {
        "train": "manifest/train.tsv",
        "valid": "manifest/valid.tsv",
        "test": "manifest/test.tsv",
    }
    # ESC50Dataset reads split_manifest_paths (filtered train/valid, raw test).
    filtered = {
        "train": "manifest_filtered/train.tsv",
        "valid": "manifest_filtered/valid.tsv",
        "test": "manifest/test.tsv",
    }
    for split, rows in rows_by_split.items():
        for relpath in {unfiltered[split], filtered[split]}:
            manifest = data_root / relpath
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with manifest.open("w", encoding="utf-8") as fh:
                for utt_id, label in rows:
                    fh.write(f"{utt_id}\t{wav_dir / f'{utt_id}.wav'}\t{label}\n")


def test_dataset_reads_a_written_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("ESC50_FOLD", "1")
    _write_split_manifests(tmp_path)

    dataset = ESC50Dataset(split="train", recipe_dir=tmp_path)

    assert len(dataset) == 2
    item = dataset[0]
    assert set(item) == {"speech", "label"}
    assert item["label"] == "class_a"
    assert item["speech"].shape == (1600,)
    assert item["speech"].dtype == np.float32


def test_dataset_valid_and_test_splits_both_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("ESC50_FOLD", "1")
    _write_split_manifests(tmp_path)

    valid = ESC50Dataset(split="valid", recipe_dir=tmp_path)
    test = ESC50Dataset(split="test", recipe_dir=tmp_path)

    assert len(valid) == 1
    assert len(test) == 1
    assert valid[0]["label"] == "class_a"
    assert test[0]["label"] == "class_b"


def test_dataset_requires_explicit_preparation(tmp_path, monkeypatch):
    """Without any manifest built, construction raises instead of building."""
    monkeypatch.setenv("ESC50_FOLD", "1")

    with pytest.raises(RuntimeError, match="not built yet"):
        ESC50Dataset(split="train", recipe_dir=tmp_path)


def test_dataset_rejects_unknown_split(tmp_path, monkeypatch):
    monkeypatch.setenv("ESC50_FOLD", "1")
    _write_split_manifests(tmp_path)

    with pytest.raises(ValueError, match="Unknown split"):
        ESC50Dataset(split="bogus", recipe_dir=tmp_path)


def test_dataset_raises_when_the_filtered_manifest_is_missing(tmp_path, monkeypatch):
    """is_built() only guarantees the *unfiltered* manifests exist.

    If remove_long_short has not produced manifest_filtered/train.tsv yet,
    constructing the train split must still fail clearly rather than read
    stale or absent data.
    """
    monkeypatch.setenv("ESC50_FOLD", "1")
    _write_split_manifests(tmp_path)
    data_root = resolve_data_root(tmp_path)
    (data_root / "manifest_filtered" / "train.tsv").unlink()

    with pytest.raises(FileNotFoundError, match="Manifest not found"):
        ESC50Dataset(split="train", recipe_dir=tmp_path)
