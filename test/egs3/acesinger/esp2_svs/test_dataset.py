"""Tests for the ACE-Opencpop dataset of the SVS recipe."""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf

from egs3.acesinger.esp2_svs.dataset import Dataset
from espnet2.fileio.npy_scp import NpyScpWriter
from espnet3.components.data.base_dataset import BaseDataset

LABEL = "0.000 0.090 y 0.090 0.232 v 0.232 0.300 SP"
SCORE = {
    "tempo": 59,
    "item_list": ["st", "et", "lyric", "midi", "phns"],
    "note": [[0.0, 0.232, "y_v", 60, "y_v"], [0.232, 0.3, "SP", 0, "SP"]],
}


def _manifest(tmp_path):
    wav_path = tmp_path / "utt1.wav"
    sf.write(wav_path, np.zeros(13230, dtype=np.float32), 44100)
    manifest = tmp_path / "test.tsv"
    row = ["utt1", str(wav_path), "y v SP", "7", LABEL, json.dumps(SCORE)]
    manifest.write_text("\t".join(row) + "\n", encoding="utf-8")
    return manifest, wav_path


def test_training_item_has_the_flat_typed_fields(tmp_path):
    manifest, _ = _manifest(tmp_path)
    dataset = Dataset(split="train", manifest_path=manifest)
    assert isinstance(dataset, BaseDataset)
    item = dataset[0]
    assert sorted(item) == ["label", "score", "sids", "singing", "text"]
    assert item["text"] == "y v SP"
    assert item["sids"] == 7
    times, phones = item["label"]
    assert phones == ["y", "v", "SP"]
    assert times.shape == (3, 2)
    assert item["score"] == (59, SCORE["note"])
    assert item["singing"].dtype == np.float32


def test_inference_item_adds_the_id_and_the_reference_path(tmp_path):
    manifest, wav_path = _manifest(tmp_path)
    item = Dataset(split="test", manifest_path=manifest, inference=True)[0]
    assert item["utt_id"] == "utt1"
    assert item["wav_path"] == str(wav_path)
    assert item["sids"] == 7
    assert "singing" in item and "label" in item and "score" in item


def test_collected_features_are_declared_and_returned(tmp_path):
    manifest, _ = _manifest(tmp_path)
    feats_dir = tmp_path / "collect_feats"
    feats_dir.mkdir()
    for name, dims in (("feats", 80), ("pitch", 1)):
        writer = NpyScpWriter(feats_dir / f"data_{name}", feats_dir / f"{name}.scp")
        writer["0"] = np.ones((26, dims), dtype=np.float32)
        writer.close()
    dataset = Dataset(
        split="train", manifest_path=manifest, collect_feats_dir=feats_dir
    )
    item = dataset[0]
    assert {f.name: f.kind for f in dataset.fields}["pitch"] == "svs_feats"
    assert item["feats"].shape == (26, 80)
    assert item["pitch"].shape == (26, 1)
