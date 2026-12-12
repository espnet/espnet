"""Tests for the mini AN4 BEATs dataset in egs3/mini_an4/esp2_beats/dataset/."""

import numpy as np
import pytest
import soundfile as sf

from egs3.mini_an4.esp2_beats import dataset as dataset_module
from egs3.mini_an4.esp2_beats.dataset import builder
from egs3.mini_an4.esp2_beats.dataset.dataset import MiniAn4BeatsDataset

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                      | Description               |
# |------------------------------------------------|---------------------------|
# | test_module_exports_its_own_builder            | No sibling-recipe builder.|
# | test_dataset_reads_the_built_manifest          | speech only, float32.     |
# | test_dataset_adds_targets_by_index             | target read by index.     |
# | test_dataset_does_not_build_missing_manifests  | Points at create_dataset. |
# | test_dataset_rejects_unknown_split             | Unknown split raises.     |


def _build(recipe_dir, num_items=2):
    """Write the valid manifest the builder would write, with tiny WAVs."""
    data_root = recipe_dir / builder._CFG["data_path"]
    manifest = data_root / builder._CFG["manifest_paths"]["valid"]
    manifest.parent.mkdir(parents=True)
    rows = []
    for index in range(num_items):
        wav_path = data_root / "wav" / f"utt{index}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        # A different length per item, so items cannot be confused.
        sf.write(str(wav_path), np.zeros(1600 * (index + 1), np.float32), 16000)
        rows.append(f"utt{index}\t{wav_path}\tTRANSCRIPT {index}\n")
    manifest.write_text("".join(rows), encoding="utf-8")


def test_module_exports_its_own_builder():
    assert dataset_module.Dataset is MiniAn4BeatsDataset
    assert dataset_module.DatasetBuilder is builder.MiniAn4Builder
    assert dataset_module.DatasetBuilder.__module__ == (
        "egs3.mini_an4.esp2_beats.dataset.builder"
    )


def test_dataset_reads_the_built_manifest(tmp_path):
    _build(tmp_path)

    dataset = MiniAn4BeatsDataset("valid", recipe_dir=tmp_path)

    assert len(dataset) == 2
    assert [(f.name, f.kind) for f in dataset.fields] == [("speech", "audio")]
    sample = dataset[1]
    assert sorted(sample) == ["speech"]
    assert sample["speech"].dtype == np.float32
    assert sample["speech"].shape == (3200,)


def test_dataset_adds_targets_by_index(tmp_path):
    _build(tmp_path)
    target_path = tmp_path / "target.scp"
    target_path.write_text("0 3 4\n1 5 6 7\n", encoding="utf-8")

    dataset = MiniAn4BeatsDataset("valid", recipe_dir=tmp_path, target_path=target_path)

    assert [f.name for f in dataset.fields] == ["speech", "target"]
    assert dataset[0]["target"] == "3 4"
    assert dataset[1]["target"] == "5 6 7"


def test_dataset_does_not_build_missing_manifests(tmp_path):
    with pytest.raises(FileNotFoundError, match="create_dataset"):
        MiniAn4BeatsDataset("valid", recipe_dir=tmp_path)
    # Nothing was extracted or written by the constructor.
    assert list(tmp_path.iterdir()) == []


def test_dataset_rejects_unknown_split(tmp_path):
    _build(tmp_path)
    with pytest.raises(ValueError, match="Unknown split 'dev'"):
        MiniAn4BeatsDataset("dev", recipe_dir=tmp_path)
