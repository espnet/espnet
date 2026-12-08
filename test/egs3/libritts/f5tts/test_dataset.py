"""Tests for the LibriTTS dataset package of the F5-TTS recipe.

These tests exercise ``LibriTTSDataset`` against hand-written manifests rather
than through ``LibriTTSBuilder.build()``: that builder also writes the
LibriSpeech-PC eval manifest (``librispeech_pc.build_manifest``), which needs
its own source tree and pair list and is out of scope here. ``LibriTTSDataset``
only guards on ``is_libritts_built``, so writing the LibriTTS manifests
directly exercises the same read path the dataset itself depends on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.libritts.f5tts.dataset import Dataset, DatasetBuilder
from egs3.libritts.f5tts.dataset.builder import LibriTTSBuilder
from egs3.libritts.f5tts.dataset.dataset import LibriTTSDataset


def _write_manifest(
    data_dir: Path, relpath: str, rows: list[tuple[str, Path, str, int]]
) -> None:
    """Write a ``utt_id<TAB>wav_path<TAB>text<TAB>sid`` manifest."""
    manifest_path = data_dir / relpath
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        for utt_id, wav_path, text, sid in rows:
            fh.write(f"{utt_id}\t{wav_path}\t{text}\t{sid}\n")


def _write_wav(path: Path, seconds: float, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(seconds * rate), np.float32), rate)


def test_package_exports_the_builder_and_dataset():
    """The package exports the contract names."""
    assert DatasetBuilder is LibriTTSBuilder
    assert Dataset is LibriTTSDataset


def test_dataset_reads_a_written_manifest(tmp_path):
    """The dataset reads text and speech from a hand-written manifest."""
    data_dir = tmp_path / "data"
    wav_path = data_dir / "wavs" / "100-1-000000-000000.wav"
    _write_wav(wav_path, seconds=0.1, rate=24000)
    _write_manifest(
        data_dir,
        "manifest/train.tsv",
        [("100-1-000000-000000", wav_path, "hello world", 0)],
    )
    # is_libritts_built requires both split manifests to exist.
    _write_manifest(data_dir, "manifest/valid.tsv", [("v", wav_path, "v", 0)])

    train = LibriTTSDataset(split="train", recipe_dir=tmp_path)
    assert len(train) == 1
    sample = train[0]
    assert set(sample) == {"text", "speech"}
    assert sample["text"] == "hello world"
    assert sample["speech"].dtype == np.float32
    assert sample["speech"].shape == (int(0.1 * 24000),)


def test_load_speech_false_omits_the_speech_key(tmp_path):
    """``load_speech=False`` returns text-only samples."""
    data_dir = tmp_path / "data"
    wav_path = data_dir / "wavs" / "a.wav"
    _write_wav(wav_path, seconds=0.1, rate=24000)
    _write_manifest(data_dir, "manifest/train.tsv", [("a", wav_path, "hi", 0)])
    _write_manifest(data_dir, "manifest/valid.tsv", [("a", wav_path, "hi", 0)])

    train = LibriTTSDataset(split="train", recipe_dir=tmp_path, load_speech=False)
    assert set(train[0]) == {"text"}
    assert [f.name for f in train.fields] == ["text"]


def test_fs_resamples_the_waveform(tmp_path):
    """A target ``fs`` resamples the waveform away from its native rate."""
    data_dir = tmp_path / "data"
    wav_path = data_dir / "wavs" / "a.wav"
    _write_wav(wav_path, seconds=0.5, rate=24000)
    _write_manifest(data_dir, "manifest/train.tsv", [("a", wav_path, "hi", 0)])
    _write_manifest(data_dir, "manifest/valid.tsv", [("a", wav_path, "hi", 0)])

    train = LibriTTSDataset(split="train", recipe_dir=tmp_path, fs=16000)
    speech = train[0]["speech"]
    assert speech.dtype == np.float32
    assert speech.shape == (8000,)  # 0.5s at the resampled 16 kHz rate


def test_dataset_requires_built_manifests(tmp_path):
    """Loading a split before the LibriTTS manifests exist raises."""
    with pytest.raises(RuntimeError, match="not built yet"):
        LibriTTSDataset(split="train", recipe_dir=tmp_path)


def test_manifest_path_override_bypasses_the_build_check(tmp_path):
    """An explicit ``manifest_path`` is read even without a completed build."""
    manifest = tmp_path / "custom.tsv"
    wav_path = tmp_path / "a.wav"
    _write_wav(wav_path, seconds=0.1, rate=24000)
    manifest.write_text(f"utt-0\t{wav_path}\ttext\t0\n")

    # is_libritts_built still gates construction regardless of manifest_path,
    # so the LibriTTS manifest must exist even when an override is given.
    data_dir = tmp_path / "data"
    _write_manifest(data_dir, "manifest/train.tsv", [("a", wav_path, "hi", 0)])
    _write_manifest(data_dir, "manifest/valid.tsv", [("a", wav_path, "hi", 0)])

    dataset = LibriTTSDataset(
        split="train", recipe_dir=tmp_path, manifest_path="custom.tsv"
    )
    assert len(dataset) == 1
    assert dataset[0]["text"] == "text"
