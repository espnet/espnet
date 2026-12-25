"""Tests for the AISHELL-1 + LibriSpeech transducer recipe."""

import pytest

pytest.importorskip("omniio")
pytest.importorskip("duckdb")

from egs3.aishell_librispeech.transducer.dataset import Dataset  # noqa: E402
from egs3.aishell_librispeech.transducer.src.tokenizer import (  # noqa: E402
    gather_training_text,
)
from egs3.librispeech_100.esp2_asr.dataset.omniio import (  # noqa: E402
    DatasetBuilder,
)
from test.egs3.aishell.transducer.test_aishell_transducer import (  # noqa: E402
    _write_dump,
)
from test.egs3.librispeech_100.esp2_asr.test_librispeech_100_omniio_builder import (  # noqa: E402, E501
    _write_tree,
)


@pytest.fixture
def dump(tmp_path, monkeypatch):
    """Return a dump root holding both toy corpora."""
    monkeypatch.delenv("OMNIIO_DUMP_ROOT", raising=False)
    monkeypatch.delenv("LIBRISPEECH", raising=False)
    root = tmp_path / "dump"
    source = tmp_path / "LibriSpeech"
    _write_tree(source)
    DatasetBuilder().build(
        recipe_dir=tmp_path, source_dir=source, dump_root=root, num_workers=0
    )
    _write_dump(root)
    return root


def test_dataset_reads_both_corpora(dump):
    """Each corpus gives its own audio and transcripts."""
    chinese = Dataset(corpus="aishell", split="train", dump_root=dump)
    english = Dataset(corpus="librispeech", split="train-clean-100", dump_root=dump)
    assert chinese[0]["text"] == "天气好"
    assert [english[i]["text"] for i in range(2)] == ["HELLO WORLD", "GOOD BYE"]
    assert english.get_item_lengths().tolist() == [1600, 3200]


def test_max_hours_keeps_a_fixed_subset(dump):
    """The subset holds at most the requested audio and does not change."""

    def keys():
        dataset = Dataset(
            corpus="librispeech",
            split="train-clean-100",
            max_hours=3500 / 16000 / 3600,
            dump_root=dump,
        )
        assert dataset.get_item_lengths().sum() <= 3500
        return dataset.keys()

    first = keys()
    assert len(first) == 1
    assert keys() == first


def test_dataset_rejects_bad_arguments(dump):
    """An unknown corpus or a missing dump root is an error."""
    with pytest.raises(ValueError, match="Unknown corpus"):
        Dataset(corpus="csj", split="train", dump_root=dump)
    with pytest.raises(ValueError, match="OMNIIO_DUMP_ROOT"):
        Dataset(corpus="aishell", split="train")


def test_gather_training_text(dump):
    """One transcript per utterance of every subset, in order."""
    subsets = [
        {"corpus": "aishell", "split": "train"},
        {"corpus": "librispeech", "split": "train-clean-100"},
    ]
    assert gather_training_text(subsets, dump_root=dump) == [
        "天气好",
        "HELLO WORLD",
        "GOOD BYE",
    ]
    with pytest.raises(ValueError):
        gather_training_text([{"corpus": "csj", "split": "train"}], dump_root=dump)
