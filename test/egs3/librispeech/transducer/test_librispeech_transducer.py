"""Tests for the configs of the LibriSpeech 960h transducer recipe."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import soundfile
from hydra.utils import get_class

import espnet3.systems.base.system  # noqa: F401  (registers the resolvers)
from egs3.librispeech.transducer.dataset.builder import LibriSpeechOmniIOBuilder
from espnet3.utils.config_utils import load_and_merge_config

CONF = Path(__file__).parents[4] / "egs3/librispeech/transducer/conf"
SPLITS = LibriSpeechOmniIOBuilder.splits


def _load(name):
    return load_and_merge_config(
        CONF / name,
        config_name="training.yaml",
        default_package="egs3.TEMPLATE.transducer",
        resolve=False,
    )


@pytest.mark.parametrize("name", sorted(p.name for p in CONF.glob("training_*.yaml")))
def test_training_config_names_existing_classes(name):
    """The three train splits are listed and every loss class can be imported."""
    config = _load(name)
    assert len(config.dataset.train) == 3
    assert len(config.model.losses) == 2
    for loss in config.model.losses.values():
        get_class(loss["_target_"])


@pytest.mark.parametrize("name", sorted(p.name for p in CONF.glob("inference*.yaml")))
def test_inference_config_names_an_existing_search(name):
    """The search of every inference config can be imported."""
    config = load_and_merge_config(
        CONF / name,
        config_name="inference.yaml",
        default_package="egs3.TEMPLATE.transducer",
        resolve=False,
    )
    get_class(config.model.search["_target_"])
    assert len(config.dataset.test) == 4


def test_missing_config_is_an_error():
    """A config that does not exist is reported."""
    with pytest.raises(FileNotFoundError):
        _load("training_missing.yaml")


def test_960h_config_reads_what_its_builder_dumps(tmp_path, monkeypatch):
    """Every split and the tokenizer text of the config resolve in the dump."""
    pytest.importorskip("omniio")
    pytest.importorskip("duckdb")
    for index, split in enumerate(SPLITS):
        chapter = tmp_path / "raw" / split / "1" / "2"
        chapter.mkdir(parents=True)
        utt_id = f"1-2-{index:04d}"
        soundfile.write(chapter / f"{utt_id}.flac", np.zeros(800), 16000)
        (chapter / "1-2.trans.txt").write_text(f"{utt_id} {split.upper()}\n")

    monkeypatch.delenv("LIBRISPEECH", raising=False)
    (tmp_path / "raw").rename(tmp_path / "LibriSpeech")
    builder = LibriSpeechOmniIOBuilder()
    paths = {
        "recipe_dir": tmp_path / "recipe",
        "source_dir": tmp_path / "LibriSpeech",
        "dump_root": tmp_path / "dump",
    }
    assert builder.is_source_prepared(**paths)
    assert not builder.is_built(**paths)

    builder.build(**paths, num_workers=0)

    assert builder.is_built(**paths)
    config = _load("training_pruned_rnnt_e12_d512_sp.yaml")
    for entry in list(config.dataset.train) + list(config.dataset.valid):
        split = entry.data_src_args.split
        data_src = importlib.import_module(entry.data_src)
        dataset = data_src.Dataset(split=split, dump_root=tmp_path / "dump")
        assert dataset[0]["text"] == split.upper()
        assert len(dataset[0]["speech"]) == 800
    builder = config.tokenizer.text_builder
    module, name = builder.func.rsplit(".", 1)
    texts = getattr(importlib.import_module(module), name)(
        dump_root=tmp_path / "dump", query=builder.query
    )
    assert sorted(texts) == [s.upper() for s in SPLITS if s.startswith("train")]


def test_finished_dump_needs_no_source(tmp_path, monkeypatch):
    """With every split dumped, the raw corpus is no longer required."""
    pytest.importorskip("omniio")
    pytest.importorskip("duckdb")
    monkeypatch.delenv("LIBRISPEECH", raising=False)
    monkeypatch.delenv("OMNIIO_DUMP_ROOT", raising=False)
    for split in SPLITS:
        chapter = tmp_path / "LibriSpeech" / split / "1" / "2"
        chapter.mkdir(parents=True)
        soundfile.write(chapter / "1-2-0000.flac", np.zeros(800), 16000)
        (chapter / "1-2.trans.txt").write_text("1-2-0000 HELLO\n")
    builder = LibriSpeechOmniIOBuilder()
    paths = {"recipe_dir": tmp_path / "recipe", "dump_root": tmp_path / "dump"}
    builder.build(**paths, source_dir=tmp_path / "LibriSpeech", num_workers=0)
    assert builder.is_source_prepared(**paths, source_dir=tmp_path / "missing")


def test_build_without_source_fails(tmp_path, monkeypatch):
    """Building with no corpus and no dump reports the missing source."""
    pytest.importorskip("omniio")
    monkeypatch.delenv("LIBRISPEECH", raising=False)
    monkeypatch.delenv("OMNIIO_DUMP_ROOT", raising=False)
    builder = LibriSpeechOmniIOBuilder()
    paths = {"recipe_dir": tmp_path / "recipe", "dump_root": tmp_path / "dump"}
    assert not builder.is_source_prepared(**paths)
    with pytest.raises(FileNotFoundError, match="LibriSpeech source not found"):
        builder.build(**paths, num_workers=0)
