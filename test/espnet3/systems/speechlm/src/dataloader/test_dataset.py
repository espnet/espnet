"""Unit tests for `espnet3.systems.speechlm.src.dataloader.dataset`."""

import json

import pytest

from espnet3.systems.speechlm.src.dataloader.dataset import (
    CombinedDataset,
    SingleDataset,
)


def _write_text_dataset(directory, name, rows):
    txt = directory / f"{name}.txt"
    txt.write_text("".join(f"{k} {v}\n" for k, v in rows), encoding="utf-8")
    manifest = directory / f"{name}.json"
    manifest.write_text(
        json.dumps(
            {
                "data_entry": [{"name": "text1", "path": str(txt), "reader": "text"}],
                "samples": [k for k, _ in rows],
            }
        ),
        encoding="utf-8",
    )
    return str(manifest)


def test_single_dataset_shards_by_rank_and_indexes_by_sample_id(tmp_path):
    manifest = _write_text_dataset(
        tmp_path, "d1", [("u0", "zero"), ("u1", "one"), ("u2", "two"), ("u3", "three")]
    )
    ds0 = SingleDataset(manifest, rank=0, world_size=2)
    ds1 = SingleDataset(manifest, rank=1, world_size=2)
    assert ds0.sample_ids == ["u0", "u2"]
    assert ds1.sample_ids == ["u1", "u3"]
    assert ds0.entries == ["text1"]
    assert ds0["u2"] == {"text1": "two"}


def test_combined_dataset_merges_and_validates(tmp_path):
    m1 = _write_text_dataset(tmp_path, "a", [("u1", "hello")])
    m2 = _write_text_dataset(tmp_path, "b", [("u2", "world")])

    combined = CombinedDataset(datasets=[("a", m1), ("b", m2)], num_worker=1)
    assert len(combined) == 2
    assert set(combined.dataset_names) == {"a", "b"}
    assert combined[("text_only", "a", "u1")] == (
        ("text_only", "a", "u1"),
        {"text1": "hello"},
    )
    combined.verify_subset_entries("text_only", "a", ["text1"])
    with pytest.raises(ValueError, match="missing in dataset"):
        combined.verify_subset_entries("asr", "a", ["audio1"])

    with pytest.raises(ValueError, match="Duplicate dataset name"):
        CombinedDataset(datasets=[("a", m1), ("a", m2)], num_worker=1)
