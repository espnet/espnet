"""Tests for the AISHELL-1 transducer recipe."""

import io

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("omniio")
duckdb = pytest.importorskip("duckdb")

from egs3.aishell.transducer.dataset import Dataset, DatasetBuilder  # noqa: E402
from egs3.aishell.transducer.src.token_list import write_token_list  # noqa: E402


def _write_dump(root):
    """Write an AISHELL-1 omniio dump with one utterance per split."""
    directory = root / "audio" / "aishell_1"
    directory.mkdir(parents=True)
    blob, rows = b"", []
    for split, samples in (("train", 1600), ("dev", 2400), ("test", 3200)):
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(samples, dtype=np.float32), 16000, format="FLAC")
        data = buffer.getvalue()
        rows.append(
            f"('wav/{split}/S1/utt_{split}.wav', 0, {len(blob)}, "
            f"{len(blob) + len(data)}, {samples})"
        )
        blob += data
    (directory / "blob_0.bin").write_bytes(blob)
    duckdb.execute(
        f"COPY (SELECT * FROM (VALUES {', '.join(rows)}) "
        "t(id, bin_index, start_byte, end_byte, samples)) "
        f"TO '{directory / 'metadata.parquet'}' (FORMAT PARQUET)"
    )
    (directory / "aishell_transcript_v0.8.txt").write_text(
        "utt_train 天 气 好\nutt_dev 天 气\nutt_test 好\n", encoding="utf-8"
    )


@pytest.fixture
def dump(tmp_path, monkeypatch):
    """Return the root of the toy dump."""
    monkeypatch.delenv("OMNIIO_DUMP_ROOT", raising=False)
    _write_dump(tmp_path)
    return tmp_path


def test_dataset_reads_split_without_spaces(dump):
    """Audio and the transcript of one split, with characters joined."""
    dataset = Dataset(split="train", dump_root=dump)
    assert len(dataset) == 1
    assert dataset[0]["text"] == "天气好"
    assert dataset[0]["speech"].shape == (1600,)
    assert dataset.get_item_lengths().tolist() == [1600]


def test_dataset_rejects_bad_arguments(dump):
    """An unknown split or a missing dump root is an error."""
    with pytest.raises(ValueError, match="Unknown split"):
        Dataset(split="valid", dump_root=dump)
    with pytest.raises(ValueError, match="OMNIIO_DUMP_ROOT"):
        Dataset(split="train")


def test_write_token_list(dump, tmp_path):
    """Characters are ordered by count between the special tokens."""
    path = tmp_path / "data" / "tokens.txt"
    size = write_token_list(path, dump_root=dump)
    tokens = path.read_text(encoding="utf-8").splitlines()
    assert size == len(tokens) == 6
    assert tokens[:2] == ["<blank>", "<unk>"] and tokens[-1] == "<sos/eos>"
    assert sorted(tokens[2:-1]) == sorted("天气好")


def test_write_token_list_needs_a_dump_root(tmp_path, monkeypatch):
    """Without a dump there is nothing to count."""
    monkeypatch.delenv("OMNIIO_DUMP_ROOT", raising=False)
    with pytest.raises(ValueError):
        write_token_list(tmp_path / "tokens.txt")


def test_builder_dumps_what_the_dataset_reads(tmp_path, monkeypatch):
    """A dump built from the raw corpus is complete and holds its splits."""
    monkeypatch.delenv("AISHELL", raising=False)
    corpus = tmp_path / "raw" / "data_aishell"
    (corpus / "transcript").mkdir(parents=True)
    lines = []
    for split, name in (("train", "A1"), ("dev", "A2")):
        wave_dir = corpus / "wav" / split / "S1"
        wave_dir.mkdir(parents=True)
        sf.write(wave_dir / f"{name}.wav", np.zeros(800), 16000)
        lines.append(f"{name} 你 好\n")
    (corpus / "transcript" / "aishell_transcript_v0.8.txt").write_text(
        "".join(lines), encoding="utf-8"
    )
    builder = DatasetBuilder()
    paths = {"source_dir": tmp_path / "raw", "dump_root": tmp_path / "dump"}
    assert builder.is_source_prepared(**paths)
    assert not builder.is_built(**paths)
    with pytest.raises(FileNotFoundError, match="openslr"):
        builder.prepare_source()

    builder.build(**paths, num_workers=0)

    assert builder.is_built(**paths)
    for split in ("train", "dev"):
        dataset = Dataset(split, dump_root=tmp_path / "dump")
        assert len(dataset) == 1
        assert dataset[0]["text"] == "你好"
        assert len(dataset[0]["speech"]) == 800
