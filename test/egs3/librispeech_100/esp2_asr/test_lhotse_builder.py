"""Tests for the LibriSpeech 100h Lhotse builder/dataset wiring.

# Test Case Summary
| Test | Description |
|---|---|
| test_default_dataset_module_exports_raw_directory_classes | Default stays non-Lhotse |
| test_lhotse_builder_inherits_raw_directory_source_validation | No duplicated logic |
| test_lhotse_config_merges_required_splits_from_base_config | One source of truth |
| test_lhotse_builder_dataset_dir_respects_an_explicit_new_path | New path kept |
| test_lhotse_builder_build_raises_without_lhotse_installed | A clear RuntimeError |
| test_lhotse_dataset_module_exposes_a_dataset_alias | data_src can import it |
| test_lhotse_builder_is_built_reports_once_manifests_exist | Reflects disk state |
"""

from __future__ import annotations

import pytest

import egs3.librispeech_100.esp2_asr.dataset as dataset_module
import egs3.librispeech_100.esp2_asr.dataset.builder as builder_module
import egs3.librispeech_100.esp2_asr.dataset.lhotse_builder as lhotse_builder_module
import egs3.librispeech_100.esp2_asr.dataset.lhotse_dataset as lhotse_dataset_module
from egs3.librispeech_100.esp2_asr.dataset.builder import LibriSpeech100Builder
from egs3.librispeech_100.esp2_asr.dataset.data_utils import LHOTSE_ELEMENTS
from egs3.librispeech_100.esp2_asr.dataset.dataset import LibriSpeech100Dataset
from egs3.librispeech_100.esp2_asr.dataset.lhotse_builder import (
    LibriSpeech100LhotseBuilder,
)
from egs3.librispeech_100.esp2_asr.dataset.lhotse_dataset import (
    LibriSpeech100LhotseDataset,
)


def test_default_dataset_module_exports_raw_directory_classes():
    assert dataset_module.Dataset is LibriSpeech100Dataset
    assert dataset_module.DatasetBuilder is LibriSpeech100Builder


def test_lhotse_builder_inherits_raw_directory_source_validation():
    assert issubclass(LibriSpeech100LhotseBuilder, LibriSpeech100Builder)


def test_lhotse_config_merges_required_splits_from_base_config():
    assert (
        lhotse_builder_module._CFG["required_splits"]
        == builder_module._CFG["required_splits"]
    )
    assert "dataset_dir" in lhotse_builder_module._CFG


def test_lhotse_builder_dataset_dir_respects_an_explicit_new_path(tmp_path):
    builder = LibriSpeech100LhotseBuilder()
    new_path = tmp_path / "not-created-yet"
    assert not new_path.exists()

    assert builder.dataset_dir(new_path) == new_path


def test_lhotse_builder_build_raises_without_lhotse_installed(monkeypatch, tmp_path):
    builder = LibriSpeech100LhotseBuilder()
    monkeypatch.setattr(builder, "prepare_source", lambda **_: None)
    monkeypatch.setattr(builder, "_is_manifest_ready", lambda dataset_dir: False)
    monkeypatch.setattr(lhotse_builder_module, "prepare_librispeech", None)

    with pytest.raises(RuntimeError, match="lhotse is required"):
        builder.build(recipe_dir=tmp_path)


def test_lhotse_dataset_module_exposes_a_dataset_alias():
    assert lhotse_dataset_module.Dataset is LibriSpeech100LhotseDataset


def test_lhotse_builder_is_built_reports_once_manifests_exist(monkeypatch, tmp_path):
    builder = LibriSpeech100LhotseBuilder()
    monkeypatch.setattr(builder, "is_source_prepared", lambda **_: True)
    monkeypatch.setattr(
        lhotse_builder_module,
        "_CFG",
        {**lhotse_builder_module._CFG, "required_splits": ["dev-clean"]},
    )

    assert builder.is_built(recipe_dir=tmp_path, dataset_dir=tmp_path) is False

    for element in LHOTSE_ELEMENTS:
        (tmp_path / f"dev-clean_{element}.{builder.file_format}").touch()

    assert builder.is_built(recipe_dir=tmp_path, dataset_dir=tmp_path) is True
