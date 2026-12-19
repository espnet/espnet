"""Tests for the ACE-Opencpop builder and dataset of the GAN SVS recipe."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from egs3.acesinger.esp2_gan_svs.dataset import (
    Dataset,
    DatasetBuilder,
    gather_training_text,
)
from egs3.acesinger.esp2_gan_svs.dataset.builder import get_hf_dataset_path
from espnet2.fileio.npy_scp import NpyScpWriter
from espnet3.components.data.base_dataset import BaseDataset

LABEL = "0.000 0.090 y 0.090 0.232 v 0.232 0.300 SP"
NOTES = [[0.0, 0.232, "y_v", 60, "y_v"], [0.232, 0.3, "SP", 0, "SP"]]

# Segment ids per Hub split, in shard order. Song 2026 is left out of train.
SEGMENTS = {
    "train": [
        "acesinger_7#2001000002",
        "acesinger_7#2026000001",
        "acesinger_7#2001000001",
    ],
    "validation": ["acesinger_7#2026000002"],
    "test": ["acesinger_7#2002000001"],
}


def _make_wav_bytes(num_samples: int, rate: int) -> bytes:
    """Return a 16-bit mono WAV file of a quiet sine as bytes."""
    t = np.arange(num_samples) / rate
    buffer = io.BytesIO()
    sf.write(buffer, 0.5 * np.sin(2 * np.pi * 440 * t), rate, format="WAV")
    return buffer.getvalue()


def _make_row(segment_id: str) -> dict:
    """Return one Hub row; 0.3 s of 48 kHz singing."""
    return {
        "audio": {"bytes": _make_wav_bytes(14400, 48000), "path": f"{segment_id}.wav"},
        "segment_id": segment_id,
        "transcription": "y v SP",
        "singer": 7,
        "label": LABEL,
        "tempo": 59,
        "note_midi": [60.0, 0.0],
        "note_phns": ["y_v", "SP"],
        "note_lyrics": ["y_v", "SP"],
        "note_start_times": [0.0, 0.232],
        "note_end_times": [0.232, 0.3],
        "phn": ["y", "v", "SP"],
        "phn_start_time": [0.0, 0.09, 0.232],
        "phn_end_time": [0.09, 0.232, 0.3],
    }


def _write_source(recipe_dir, segments=SEGMENTS) -> None:
    """Write one parquet shard per Hub split, as prepare_source downloads."""
    from datasets import Dataset as HFDataset

    data_dir = recipe_dir / "downloads" / "ace-opencpop-segments" / "data"
    data_dir.mkdir(parents=True)
    for hf_split, segment_ids in segments.items():
        rows = [_make_row(segment_id) for segment_id in segment_ids]
        HFDataset.from_list(rows).to_parquet(
            str(data_dir / f"{hf_split}-00000-of-00001.parquet")
        )


@pytest.fixture(scope="module")
def recipe_dir(tmp_path_factory):
    """A recipe directory whose three splits have been built."""
    recipe_dir = tmp_path_factory.mktemp("acesinger")
    _write_source(recipe_dir)
    DatasetBuilder().build(recipe_dir)
    return recipe_dir


def test_build_saves_each_split_sorted_without_the_skipped_song(recipe_dir):
    builder = DatasetBuilder()
    assert builder.is_source_prepared(recipe_dir)
    assert builder.is_built(recipe_dir)
    ids = [
        Dataset(split=split, recipe_dir=recipe_dir, inference=True)[i]["utt_id"]
        for split, size in (("train", 2), ("valid", 1), ("test", 1))
        for i in range(size)
    ]
    # Only the training split drops song 2026.
    assert ids == [
        "acesinger_7#2001000001",
        "acesinger_7#2001000002",
        "acesinger_7#2026000002",
        "acesinger_7#2002000001",
    ]
    assert len(Dataset(split="train", recipe_dir=recipe_dir)) == 2
    # The parquet read cache is removed once a split is saved.
    assert sorted(
        p.name for p in get_hf_dataset_path(recipe_dir, "train").parent.iterdir()
    ) == [
        "test",
        "train",
        "valid",
    ]


def test_source_with_a_missing_shard_is_not_prepared(tmp_path):
    _write_source(tmp_path)
    data_dir = tmp_path / "downloads" / "ace-opencpop-segments" / "data"
    (data_dir / "test-00000-of-00001.parquet").rename(
        data_dir / "test-00000-of-00002.parquet"
    )
    builder = DatasetBuilder()
    assert not builder.is_source_prepared(tmp_path)
    assert not builder.is_built(tmp_path)


def test_build_without_a_split_raises(tmp_path):
    _write_source(tmp_path, {"train": SEGMENTS["train"]})
    with pytest.raises(RuntimeError, match="No parquet shard found for split"):
        DatasetBuilder().build(tmp_path)


def test_unknown_split_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown split 'dev'"):
        get_hf_dataset_path(tmp_path, "dev")
    with pytest.raises(FileNotFoundError, match="Run the create_dataset stage"):
        Dataset(split="train", recipe_dir=tmp_path)


def test_training_item_has_the_typed_fields(recipe_dir):
    dataset = Dataset(split="train", recipe_dir=recipe_dir)
    assert isinstance(dataset, BaseDataset)
    item = dataset[0]
    assert sorted(item) == ["label", "score", "sids", "singing", "text"]
    assert item["text"] == "y v SP"
    assert item["sids"] == 7
    times, phones = item["label"]
    assert phones == ["y", "v", "SP"]
    # Rounded to float32 and kept as float64, as label_loader does.
    assert times.dtype == np.float64
    assert times[1, 0] == np.float32(0.09)
    assert item["score"] == (59, NOTES)
    assert isinstance(item["score"][1][0][3], int)
    # 0.3 s at 48 kHz, resampled to 44.1 kHz.
    assert item["singing"].dtype == np.float32
    assert item["singing"].shape == (13230,)


def test_inference_item_adds_the_id(recipe_dir):
    item = Dataset(split="test", recipe_dir=recipe_dir, inference=True)[0]
    assert item["utt_id"] == "acesinger_7#2002000001"
    assert sorted(item) == ["label", "score", "sids", "singing", "text", "utt_id"]


def test_gather_training_text_returns_the_training_transcriptions(recipe_dir):
    assert gather_training_text(recipe_dir=recipe_dir) == ["y v SP", "y v SP"]


def test_collected_features_are_declared_and_returned(recipe_dir, tmp_path):
    feats_dir = tmp_path / "collect_feats"
    feats_dir.mkdir()
    for name, dims in (("feats", 80), ("pitch", 1)):
        writer = NpyScpWriter(feats_dir / f"data_{name}", feats_dir / f"{name}.scp")
        for idx in ("0", "1"):
            writer[idx] = np.ones((26, dims), dtype=np.float32)
        writer.close()
    dataset = Dataset(split="train", recipe_dir=recipe_dir, collect_feats_dir=feats_dir)
    item = dataset[1]
    assert {f.name: f.kind for f in dataset.fields}["pitch"] == "feature"
    assert item["feats"].shape == (26, 80)
    assert item["pitch"].shape == (26, 1)
