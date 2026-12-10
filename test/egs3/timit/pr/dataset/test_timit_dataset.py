"""Tests for the TIMIT dataset builder and dataset contract.

# Test Case Summary
| Test | Description |
|---|---|
| test_convert_phones_to_ipa_drops_silences | Dropped phones removed, rest mapped |
| test_convert_phones_to_ipa_rejects_unknown_phone | Undocumented phone raises |
| test_builder_is_source_prepared_false_without_timit | No TRAIN/TEST = missing |
| test_builder_build_writes_sorted_manifest | build() writes one sorted TSV row |
| test_dataset_declares_contract_fields | fields matches the required contract |
| test_dataset_raises_when_manifest_not_built | __init__ does not build it itself |
| test_dataset_getitem_returns_declared_fields | A built manifest's item matches |
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.timit.pr.dataset import builder as builder_module
from egs3.timit.pr.dataset.builder import TimitBuilder, convert_phones_to_ipa
from egs3.timit.pr.dataset.dataset import TimitDataset
from espnet3.contract import Field


def _write_utterance(
    source_root: Path, split: str, dialect: str, speaker: str, name: str
) -> None:
    utt_dir = source_root / split / dialect / speaker
    utt_dir.mkdir(parents=True, exist_ok=True)
    (utt_dir / f"{name}.PHN").write_text(
        "0 1600 h#\n1600 3200 sh\n3200 4800 iy\n4800 6400 h#\n", encoding="utf-8"
    )
    sf.write(str(utt_dir / f"{name}.WAV"), np.zeros(1600, dtype=np.float32), 16000)


@pytest.fixture
def timit_source(tmp_path) -> Path:
    source_root = tmp_path / "LDC93S1"
    _write_utterance(source_root, "TRAIN", "dr1", "faem0", "sa1")
    _write_utterance(source_root, "TEST", "dr2", "mjwt0", "sa2")
    return source_root


def test_convert_phones_to_ipa_drops_silences():
    assert convert_phones_to_ipa(["h#", "sh", "iy", "h#"]) == "ʃi"


def test_convert_phones_to_ipa_rejects_unknown_phone():
    with pytest.raises(KeyError):
        convert_phones_to_ipa(["xx"])


def test_builder_is_source_prepared_false_without_timit(tmp_path, monkeypatch):
    monkeypatch.delenv("TIMIT", raising=False)
    builder = TimitBuilder()
    assert not builder.is_source_prepared(recipe_dir=tmp_path)


def test_builder_build_writes_sorted_manifest(tmp_path, timit_source, monkeypatch):
    monkeypatch.setenv("TIMIT", str(timit_source))
    monkeypatch.setenv("TIMIT_OUTPUT", str(tmp_path / "data"))
    # The real corpus has exactly 6300 utterances; this fixture writes 2.
    monkeypatch.setattr(builder_module, "_EXPECTED_UTTERANCE_COUNT", 2)
    builder = TimitBuilder()

    assert builder.is_source_prepared(recipe_dir=tmp_path)
    assert not builder.is_built(recipe_dir=tmp_path)

    builder.build(recipe_dir=tmp_path)

    assert builder.is_built(recipe_dir=tmp_path)
    manifest = tmp_path / "data" / "manifest" / "test.tsv"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    # Sorted by utt_id: "dr1-..." before "dr2-...".
    assert lines[0].startswith("dr1-faem0-sa1\t")
    assert lines[0].endswith("\tʃi")


def test_builder_build_rejects_a_partial_source(tmp_path, timit_source, monkeypatch):
    """build() refuses a source tree with fewer utterances than documented.

    Otherwise a missing speaker or split silently writes a short manifest
    instead of surfacing the incomplete corpus.
    """
    monkeypatch.setenv("TIMIT", str(timit_source))
    monkeypatch.setenv("TIMIT_OUTPUT", str(tmp_path / "data"))
    monkeypatch.setattr(builder_module, "_EXPECTED_UTTERANCE_COUNT", 3)

    with pytest.raises(RuntimeError, match="2 utterance"):
        TimitBuilder().build(recipe_dir=tmp_path)
    assert not (tmp_path / "data" / "manifest" / "test.tsv").exists()


def test_builder_is_built_rejects_a_stale_partial_manifest(
    tmp_path, timit_source, monkeypatch
):
    """is_built() refuses an existing manifest with the wrong utterance count.

    A manifest left behind by an interrupted or since-shrunk build would
    otherwise be accepted as already built.
    """
    monkeypatch.setenv("TIMIT", str(timit_source))
    monkeypatch.setenv("TIMIT_OUTPUT", str(tmp_path / "data"))
    monkeypatch.setattr(builder_module, "_EXPECTED_UTTERANCE_COUNT", 2)
    TimitBuilder().build(recipe_dir=tmp_path)
    assert TimitBuilder().is_built(recipe_dir=tmp_path)

    monkeypatch.setattr(builder_module, "_EXPECTED_UTTERANCE_COUNT", 3)
    assert not TimitBuilder().is_built(recipe_dir=tmp_path)


def test_dataset_declares_contract_fields():
    assert TimitDataset.fields == (Field("speech", "audio"), Field("text", "text"))


def test_dataset_raises_when_manifest_not_built(tmp_path, monkeypatch):
    monkeypatch.delenv("TIMIT_OUTPUT", raising=False)
    with pytest.raises(RuntimeError, match="create_dataset"):
        TimitDataset(recipe_dir=tmp_path)


def test_dataset_getitem_returns_declared_fields(tmp_path, timit_source, monkeypatch):
    monkeypatch.setenv("TIMIT", str(timit_source))
    monkeypatch.setenv("TIMIT_OUTPUT", str(tmp_path / "data"))
    monkeypatch.setattr(builder_module, "_EXPECTED_UTTERANCE_COUNT", 2)
    TimitBuilder().build(recipe_dir=tmp_path)

    dataset = TimitDataset(recipe_dir=tmp_path)

    assert len(dataset) == 2
    item = dataset[0]
    assert sorted(item.keys()) == ["speech", "text"]
    assert isinstance(item["speech"], np.ndarray)
    assert item["text"] == "ʃi"
