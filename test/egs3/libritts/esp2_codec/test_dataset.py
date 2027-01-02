"""Tests for the LibriTTS dataset package of the ESP2Codec recipe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.libritts.esp2_codec.dataset import Dataset, DatasetBuilder
from egs3.libritts.esp2_codec.dataset.builder import LibriTTSBuilder
from egs3.libritts.esp2_codec.dataset.dataset import LibriTTSCodecDataset
from espnet3.components.data.base_dataset import BaseDataset

SUBSETS = [
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
    "dev-clean",
    "test-clean",
]


def _write_corpus(recipe_dir: Path, utterances_per_subset: int = 2) -> None:
    """Write a tiny LibriTTS tree under ``<recipe_dir>/downloads`` with markers."""
    root = recipe_dir / "downloads" / "LibriTTS"
    for subset_index, subset in enumerate(SUBSETS):
        speaker, chapter = f"{100 + subset_index}", "1"
        chapter_dir = root / subset / speaker / chapter
        chapter_dir.mkdir(parents=True)
        for utt in range(utterances_per_subset):
            stem = f"{speaker}_{chapter}_{utt:06d}_000000"
            sf.write(chapter_dir / f"{stem}.wav", np.zeros(2400, np.float32), 24000)
            (chapter_dir / f"{stem}.normalized.txt").write_text(f"text {utt}\n")
        (root / subset / ".complete").touch()


def test_package_exports_the_builder_and_dataset():
    """The package exports the contract names with the declared fields."""
    assert DatasetBuilder is LibriTTSBuilder
    assert Dataset is LibriTTSCodecDataset
    assert issubclass(LibriTTSCodecDataset, BaseDataset)
    assert [(f.name, f.kind) for f in LibriTTSCodecDataset.fields] == [
        ("speech", "audio"),
        ("utt_id", "text"),
        ("wav_path", "text"),
    ]


def test_builder_writes_manifests_and_dataset_reads_them(tmp_path):
    """Manifests are built from a tiny corpus and read back by the dataset."""
    _write_corpus(tmp_path)
    builder = LibriTTSBuilder()
    builder.build(recipe_dir=tmp_path)
    assert builder.is_built(recipe_dir=tmp_path)

    train = LibriTTSCodecDataset(split="train", recipe_dir=tmp_path)
    assert len(train) == 6  # 3 train subsets x 2 utterances
    assert set(train[0]) == {"speech"}
    assert train[0]["speech"].dtype == np.float32

    test = LibriTTSCodecDataset(split="test", recipe_dir=tmp_path, inference=True)
    assert len(test) == 2
    sample = test[0]
    assert set(sample) == {"speech", "utt_id", "wav_path"}
    assert sample["utt_id"] == "104-1-000000-000000"
    assert Path(sample["wav_path"]).is_file()
    # Indexing by utterance id matches positional indexing.
    assert test.keys()[0] == sample["utt_id"]
    assert np.array_equal(test[test.keys()[0]]["speech"], sample["speech"])


def test_dataset_requires_built_manifests(tmp_path):
    """Loading a split before ``create_dataset`` raises."""
    with pytest.raises(RuntimeError, match="not built yet"):
        LibriTTSCodecDataset(split="train", recipe_dir=tmp_path)


def test_manifest_path_override_bypasses_the_build_check(tmp_path):
    """An explicit ``manifest_path`` is read even without a completed build."""
    manifest = tmp_path / "custom.tsv"
    wav_path = tmp_path / "a.wav"
    sf.write(str(wav_path), np.zeros(1600, np.float32), 24000)
    manifest.write_text(f"utt-0\t{wav_path}\ttext\t0\n")

    dataset = LibriTTSCodecDataset(
        split="test", recipe_dir=tmp_path, manifest_path="custom.tsv"
    )
    assert len(dataset) == 1
    assert dataset[0]["speech"].dtype == np.float32
