"""Offline tests of the LibriSpeech 960h omniio builder and dataset."""

import numpy as np
import pyarrow.compute as compute
import pyarrow.parquet as parquet
import pytest
import soundfile as sf

pytest.importorskip("omniio")

import egs3.librispeech.esp2_asr.dataset.builder as builder_mod  # noqa: E402
from egs3.librispeech.esp2_asr.dataset import Dataset, DatasetBuilder  # noqa: E402
from egs3.librispeech.esp2_asr.dataset.dataset import (  # noqa: E402
    gather_training_text,
)

SPLITS = ["train-clean-100", "dev-clean"]
SAMPLES = [160, 320]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Write two tiny splits of two utterances each and shrink the split table."""
    monkeypatch.setitem(builder_mod._CFG, "splits", {split: 2 for split in SPLITS})
    monkeypatch.delenv("LIBRISPEECH", raising=False)

    def no_download(split, download_dir):
        raise AssertionError(f"unexpected download of {split}")

    monkeypatch.setattr(builder_mod, "download_and_extract_if_needed", no_download)
    for speaker, split in enumerate(SPLITS, start=1):
        chapter = tmp_path / "LibriSpeech" / split / str(speaker) / "2"
        chapter.mkdir(parents=True)
        lines = []
        for index, samples in enumerate(SAMPLES):
            utt_id = f"{speaker}-2-000{index}"
            audio = np.zeros(samples, dtype=np.float32)
            sf.write(chapter / f"{utt_id}.flac", audio, 16000)
            lines.append(f"{utt_id} {split.upper()} {index}\n")
        (chapter / f"{speaker}-2.trans.txt").write_text("".join(lines))
    return tmp_path / "LibriSpeech"


def _build(tmp_path, source_dir):
    DatasetBuilder().build(
        recipe_dir=tmp_path / "recipe",
        source_dir=source_dir,
        dump_root=tmp_path / "dump",
        num_workers=0,
    )
    return tmp_path / "dump"


def test_build_read_and_reuse_a_dump(tmp_path, corpus):
    root = _build(tmp_path, corpus)

    assert DatasetBuilder().is_built(dump_root=root)
    items = Dataset("dev-clean", dump_root=root)
    assert [len(items[i]["speech"]) for i in range(len(items))] == SAMPLES
    assert [items[i]["text"] for i in range(2)] == ["DEV-CLEAN 0", "DEV-CLEAN 1"]
    assert len(Dataset("dev-clean", min_samples=160, dump_root=root)) == 1
    assert len(Dataset("dev-clean", max_samples=320, dump_root=root)) == 1
    assert gather_training_text(["train-clean-100"], dump_root=root) == [
        "TRAIN-CLEAN-100 0",
        "TRAIN-CLEAN-100 1",
    ]
    # a finished dump needs neither the raw corpus nor a download
    _build(tmp_path, None)


def test_a_split_missing_its_text_is_dumped_again(tmp_path, corpus):
    root = _build(tmp_path, corpus)
    (root / "text/librispeech/dev-clean/metadata.parquet").unlink()
    assert not DatasetBuilder().is_built(dump_root=root)

    _build(tmp_path, corpus)

    assert DatasetBuilder().is_built(dump_root=root)


def test_full_sized_blobs_with_different_ids_are_refused(tmp_path, corpus):
    root = _build(tmp_path, corpus)
    path = root / "text/librispeech/dev-clean/metadata.parquet"
    table = parquet.read_table(path)
    column = table.schema.get_field_index("id")
    renamed = compute.binary_join_element_wise(table.column("id"), "x", "")
    parquet.write_table(table.set_column(column, "id", renamed), path)

    assert not DatasetBuilder().is_built(dump_root=root)
    with pytest.raises(RuntimeError, match="different utterances"):
        _build(tmp_path, corpus)
