"""Unit tests for `espnet3.systems.speechlm.src.dataloader.dataset`."""

import json
import os
from unittest.mock import patch

import pytest
import yaml

from espnet3.systems.speechlm.src.dataloader.dataset import (
    CombinedDataset,
    SingleDataset,
)


def _write_text_dataset(directory, name, rows, reader="text"):
    txt = directory / f"{name}.txt"
    txt.write_text("".join(f"{k} {v}\n" for k, v in rows), encoding="utf-8")
    manifest = directory / f"{name}.json"
    manifest.write_text(
        json.dumps(
            {
                "data_entry": [{"name": "text1", "path": str(txt), "reader": reader}],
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
    assert len(ds0) == 2
    assert ds0["u2"] == {"text1": "two"}


def test_single_dataset_unknown_reader_raises(tmp_path):
    manifest = _write_text_dataset(
        tmp_path, "bad", [("u0", "zero")], reader="nonexistent_reader"
    )
    with pytest.raises(ValueError, match="Unknown reader type"):
        SingleDataset(manifest)


def test_combined_dataset_merges_validates_and_exposes_examples(tmp_path):
    m1 = _write_text_dataset(tmp_path, "a", [("u1", "hello"), ("u3", "hi")])
    m2 = _write_text_dataset(tmp_path, "b", [("u2", "world")])

    combined = CombinedDataset(datasets=[("a", m1), ("b", m2)], num_worker=1)
    assert len(combined) == 3
    assert set(combined.dataset_names) == {"a", "b"}
    assert combined[("text_only", "a", "u1")] == (
        ("text_only", "a", "u1"),
        {"text1": "hello"},
    )
    examples = combined.get_all_examples()
    assert set(examples["a"]) == {"u1", "u3"}
    assert set(examples["b"]) == {"u2"}

    combined.verify_subset_entries("text_only", "a", ["text1"])
    with pytest.raises(ValueError, match="missing in dataset"):
        combined.verify_subset_entries("asr", "a", ["audio1"])

    with pytest.raises(ValueError, match="Duplicate dataset name"):
        CombinedDataset(datasets=[("a", m1), ("a", m2)], num_worker=1)


def test_combined_dataset_registry_loading_and_errors(tmp_path):
    m1 = _write_text_dataset(tmp_path, "reg", [("u1", "hello")])
    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.safe_dump({"reg_ds": {"path": m1}}), encoding="utf-8")

    with patch.dict(os.environ, {"ESPNET_DATASET_REGISTRY": str(registry)}):
        combined = CombinedDataset(registered_datasets=["reg_ds"], num_worker=1)
        assert "reg_ds" in combined.dataset_names
        assert len(combined) == 1

        with pytest.raises(ValueError, match="not found in registry"):
            CombinedDataset(registered_datasets=["missing_ds"], num_worker=1)

    with patch.dict(os.environ, {"ESPNET_DATASET_REGISTRY": str(tmp_path / "no.yaml")}):
        with pytest.raises(ValueError, match="not found in registry"):
            CombinedDataset(registered_datasets=["reg_ds"], num_worker=1)
