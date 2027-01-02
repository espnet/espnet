"""Tests for the dataset module of the Mini AN4 transducer recipe."""

import numpy as np
import pytest
import soundfile as sf

from egs3.mini_an4.transducer.dataset import Dataset, DatasetBuilder
from egs3.mini_an4.transducer.dataset.builder import parse_transcript_line
from egs3.mini_an4.transducer.dataset.tokenizer import gather_training_text


@pytest.fixture
def recipe(tmp_path):
    """Return a recipe directory whose manifests hold one utterance per split."""
    wav = tmp_path / "data" / "wav" / "a.wav"
    wav.parent.mkdir(parents=True)
    sf.write(str(wav), np.zeros(1600, dtype=np.float32), 16000)
    for split, text in (("train", "HELLO"), ("valid", "GOOD BYE"), ("test", "YES")):
        manifest = tmp_path / "data" / "manifest" / f"{split}.tsv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(f"utt_{split}\t{wav}\t{text}\n", encoding="utf-8")
    return tmp_path


def test_parse_transcript_line():
    """The utterance ID is rebuilt from the source ID and the markers dropped."""
    assert parse_transcript_line("<s> HELLO WORLD </s> (fcaw-an311-b)") == (
        "an311-fcaw-b",
        "fcaw-an311-b",
        "HELLO WORLD",
    )
    with pytest.raises(ValueError, match="Malformed"):
        parse_transcript_line("no source id")


def test_dataset_reads_the_built_manifests(recipe):
    """Each split's manifest gives its waveform and transcript."""
    assert DatasetBuilder().is_built(recipe_dir=recipe)
    dataset = Dataset(split="valid", recipe_dir=recipe)
    assert len(dataset) == 1
    assert dataset[0]["text"] == "GOOD BYE"
    assert dataset[0]["speech"].shape == (1600,)
    assert gather_training_text(recipe / "data" / "manifest" / "train.tsv") == ["HELLO"]


def test_dataset_rejects_bad_arguments(recipe, tmp_path):
    """An unknown split and an unbuilt recipe are errors."""
    with pytest.raises(ValueError, match="Unknown split 'dev'"):
        Dataset(split="dev", recipe_dir=recipe)
    unbuilt = tmp_path / "unbuilt"
    unbuilt.mkdir()
    assert not DatasetBuilder().is_built(recipe_dir=unbuilt)
    with pytest.raises(RuntimeError, match="not built yet"):
        Dataset(split="train", recipe_dir=unbuilt)
    with pytest.raises(FileNotFoundError):
        gather_training_text(unbuilt / "missing.tsv")
