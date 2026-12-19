"""The Mini AN4 SVS dataset reads the manifests its own builder writes."""

import numpy as np
import pytest
import soundfile as sf

from egs3.mini_an4.esp2_gan_svs.dataset import builder as svs_builder
from egs3.mini_an4.esp2_gan_svs.dataset.dataset import MiniAn4SVSDataset


def _write_manifests(recipe_dir, data_path, manifest_paths):
    """Write a one-row manifest per split under ``recipe_dir / data_path``."""
    data_root = recipe_dir / data_path
    wav_path = data_root / "a.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), np.zeros(1600, dtype=np.float32), 16000)
    for relpath in manifest_paths.values():
        manifest = data_root / relpath
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(f"utt1\t{wav_path}\tGO\n", encoding="utf-8")


@pytest.fixture
def custom_layout(tmp_path, monkeypatch):
    """Move this recipe's data_path and train manifest away from the defaults."""
    monkeypatch.setitem(svs_builder._CFG, "data_path", "custom_data")
    custom_manifest = "manifest/custom_train.tsv"
    monkeypatch.setitem(svs_builder._CFG["manifest_paths"], "train", custom_manifest)
    monkeypatch.setitem(
        svs_builder._DATASET_CFG["split_manifest_paths"], "train", custom_manifest
    )
    return tmp_path


def test_dataset_reads_its_own_builders_custom_manifest_paths(custom_layout):
    _write_manifests(custom_layout, "custom_data", svs_builder._CFG["manifest_paths"])
    assert svs_builder.MiniAn4Builder().is_built(recipe_dir=custom_layout)

    dataset = MiniAn4SVSDataset(split="train", recipe_dir=custom_layout)

    assert len(dataset) == 1
    assert dataset[0]["text"] == "G O"


def test_dataset_rejects_an_unknown_split(custom_layout):
    _write_manifests(custom_layout, "custom_data", svs_builder._CFG["manifest_paths"])
    with pytest.raises(ValueError, match="Unknown split 'unknown'"):
        MiniAn4SVSDataset(split="unknown", recipe_dir=custom_layout)


def test_dataset_asks_for_create_dataset_before_the_build(custom_layout):
    with pytest.raises(RuntimeError, match="Run --stages create_dataset"):
        MiniAn4SVSDataset(split="train", recipe_dir=custom_layout)
