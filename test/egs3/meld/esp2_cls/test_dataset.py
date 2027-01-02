"""Tests for the MELD dataset package of the ESP2CLS recipe."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.meld.esp2_cls.dataset import Dataset, DatasetBuilder
from egs3.meld.esp2_cls.dataset import builder as builder_module
from egs3.meld.esp2_cls.dataset.builder import MELDBuilder
from egs3.meld.esp2_cls.dataset.dataset import MELDDataset
from espnet3.components.data.base_dataset import BaseDataset


@pytest.fixture(autouse=True)
def _isolate_meld_environment(monkeypatch):
    """Keep every test's source and output inside its own tmp_path.

    MELD and MELD_OUTPUT (dataset/config.yaml) can point at a real corpus
    and real prepared outputs on a developer's machine; without this, a
    builder/dataset call in these tests would select or overwrite those
    instead of the fixture under tmp_path.
    """
    monkeypatch.delenv("MELD", raising=False)
    monkeypatch.delenv("MELD_OUTPUT", raising=False)


_SPLIT_CSV_ROWS = {
    "train": [
        ("0", "0", "1", "1", "Ross", "joy"),
        ("0", "1", "1", "1", "Monica", "anger"),
    ],
    "valid": [("1", "0", "2", "3", "Phoebe", "sadness")],
    "test": [("2", "0", "3", "5", "Chandler", "neutral")],
}


def _write_corpus(source_root: Path) -> None:
    """Write a tiny MELD source tree of CSV annotations and placeholder clips."""
    metadata_dir = source_root / "data"
    metadata_dir.mkdir(parents=True)
    for split, rows in _SPLIT_CSV_ROWS.items():
        clip_dir = source_root / "wavs" / split
        clip_dir.mkdir(parents=True)
        csv_name = {
            "train": "train_sent_emo.csv",
            "valid": "valid_sent_emo.csv",
            "test": "test_sent_emo.csv",
        }[split]
        with (metadata_dir / csv_name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "Dialogue_ID",
                    "Utterance_ID",
                    "Season",
                    "Episode",
                    "Speaker",
                    "Emotion",
                ],
            )
            writer.writeheader()
            for dia, utt, season, episode, speaker, emotion in rows:
                writer.writerow(
                    {
                        "Dialogue_ID": dia,
                        "Utterance_ID": utt,
                        "Season": season,
                        "Episode": episode,
                        "Speaker": speaker,
                        "Emotion": emotion,
                    }
                )
                # Placeholder clip; conversion to WAV is mocked in these tests.
                (clip_dir / f"dia{dia}_utt{utt}.mp4").write_bytes(b"not-a-real-mp4")


def _mock_convert_clips(monkeypatch) -> None:
    """Replace real ffmpeg conversion with a WAV writer.

    The audio conversion pipeline itself is covered by
    test/espnet3/systems/esp2_cls/test_audio_conversion_*.py.
    """

    def fake_convert(conversions, data_root):
        for _clip, wav in conversions:
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav), np.zeros(1600, np.float32), 16000)

    monkeypatch.setattr(builder_module, "_convert_clips", fake_convert)


def _write_filtered_manifests(data_root: Path) -> None:
    """Mirror ``remove_long_short``'s output by copying the unfiltered manifests.

    MELDDataset reads ``manifest_filtered/{train,valid}.tsv``, which the
    ``remove_long_short`` stage writes, not ``MELDBuilder.build()``. These tests
    exercise the dataset's read path directly rather than that separate stage.
    """
    manifest_dir = data_root / "manifest"
    filtered_dir = data_root / "manifest_filtered"
    filtered_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid"):
        (filtered_dir / f"{split}.tsv").write_text(
            (manifest_dir / f"{split}.tsv").read_text()
        )


def test_package_exports_the_builder_and_dataset():
    """The package exports the contract names with the declared fields."""
    assert DatasetBuilder is MELDBuilder
    assert Dataset is MELDDataset
    assert issubclass(MELDDataset, BaseDataset)
    assert [(f.name, f.kind) for f in MELDDataset.fields] == [
        ("speech", "audio"),
        ("label", "text"),
    ]


def test_builder_writes_manifests_and_dataset_reads_them(tmp_path, monkeypatch):
    """Manifests are built from a tiny corpus and read back by the dataset."""
    source_root = tmp_path / "download"
    _write_corpus(source_root)
    _mock_convert_clips(monkeypatch)

    builder = MELDBuilder()
    assert builder.is_source_prepared(recipe_dir=tmp_path)
    assert not builder.is_built(recipe_dir=tmp_path)

    builder.build(recipe_dir=tmp_path)

    assert builder.is_built(recipe_dir=tmp_path)
    data_root = tmp_path / "data"
    assert len((data_root / "manifest" / "train.tsv").read_text().splitlines()) == 2
    assert len((data_root / "manifest" / "valid.tsv").read_text().splitlines()) == 1
    assert len((data_root / "manifest" / "test.tsv").read_text().splitlines()) == 1

    test = MELDDataset(split="test", recipe_dir=tmp_path)
    assert len(test) == 1
    sample = test[0]
    assert set(sample) == {"speech", "label"}
    assert sample["label"] == "neutral"
    assert sample["speech"].dtype == np.float32

    _write_filtered_manifests(data_root)
    train = MELDDataset(split="train", recipe_dir=tmp_path)
    assert len(train) == 2
    assert {train[i]["label"] for i in range(2)} == {"joy", "anger"}


def test_dataset_requires_explicit_preparation(tmp_path, monkeypatch):
    """Reading a Dataset must not download the corpus or write manifests."""

    def unexpected_write(*args, **kwargs):
        pytest.fail("Dataset constructor started source or manifest preparation")

    monkeypatch.setattr(MELDBuilder, "prepare_source", unexpected_write)
    monkeypatch.setattr(MELDBuilder, "build", unexpected_write)

    with pytest.raises(RuntimeError, match="not built yet"):
        MELDDataset(split="test", recipe_dir=tmp_path)


def test_dataset_rejects_unknown_split(tmp_path, monkeypatch):
    """An unknown split raises before any manifest is read."""
    source_root = tmp_path / "download"
    _write_corpus(source_root)
    _mock_convert_clips(monkeypatch)
    MELDBuilder().build(recipe_dir=tmp_path)

    with pytest.raises(ValueError, match="Unknown split"):
        MELDDataset(split="bogus", recipe_dir=tmp_path)


def test_excluded_utterance_is_dropped_from_its_manifest(tmp_path, monkeypatch):
    """An utterance id on the exclusion list never reaches the manifest."""
    source_root = tmp_path / "download"
    _write_corpus(source_root)
    _mock_convert_clips(monkeypatch)
    monkeypatch.setitem(
        builder_module._CFG,
        "excluded_utterance_ids",
        ["Ross-dia0-utt0-sea1-epi1-train"],
    )

    MELDBuilder().build(recipe_dir=tmp_path)

    train_manifest = (tmp_path / "data" / "manifest" / "train.tsv").read_text()
    assert "Ross-dia0-utt0-sea1-epi1-train" not in train_manifest
    assert "Monica-dia0-utt1-sea1-epi1-train" in train_manifest
