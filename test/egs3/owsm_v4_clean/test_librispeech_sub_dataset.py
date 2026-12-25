"""The LibriSpeech sub-dataset's builder, on a fake corpus tree.

The flac release names the speakers of each split and the original-mp3 release
holds the chapter audio and sentence offsets. No audio is read while building,
so empty files stand in for the mp3s.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from egs3.owsm_v4_clean.esp2_s2t.dataset.sub_datasets.librispeech import (
    DatasetBuilder as LibriSpeechBuilder,
)
from egs3.owsm_v4_clean.esp2_s2t.dataset.utils import check_cache_row

FLAC_SPLITS = (
    "dev-clean",
    "dev-other",
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
)


def _chapter(mp3: Path, speaker: str, chapter: str, sentences) -> None:
    """Write one chapter's mp3 and its two sentence files."""
    directory = mp3 / speaker / chapter
    directory.mkdir(parents=True)
    (directory / f"{chapter}.mp3").write_bytes(b"")
    stem = f"{speaker}-{chapter}"
    with (
        (directory / f"{stem}.sents.seg.txt").open("w") as seg,
        (directory / f"{stem}.sents.trans.txt").open("w") as trans,
    ):
        for index, (start, end, text) in enumerate(sentences):
            utt = f"{stem}-{index:04d}"
            seg.write(f"{utt} {start} {end}\n")
            trans.write(f"{utt} {text}\n")


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """Speaker 116 in dev-clean with one chapter; 999 in train with none."""
    root = tmp_path / "librispeech"
    flac = root / "LibriSpeech"
    for name in FLAC_SPLITS:
        (flac / name).mkdir(parents=True)
    (flac / "dev-clean" / "116").mkdir()
    (flac / "train-clean-100" / "999").mkdir()
    _chapter(
        flac / "mp3",
        "116",
        "288045",
        [
            (0.5, 4.0, "HELLO   WORLD"),
            (5.0, 20.0, "SECOND SENTENCE"),
            # Past the 30 s window that starts at 0.5, so a second span.
            (40.0, 45.0, "THIRD ONE"),
        ],
    )
    return root


def test_a_tree_with_every_flac_split_is_a_source_root(corpus, tmp_path):
    builder = LibriSpeechBuilder()
    assert builder.is_valid_source_root(corpus)
    assert not builder.is_valid_source_root(tmp_path)


def test_a_chapter_becomes_30_second_spans_along_its_timeline(corpus):
    rows = list(LibriSpeechBuilder().iter_rows(corpus, "dev"))

    assert [row["utt_id"] for row in rows] == [
        "LibriSpeech_116_288045_000000500_000020000_en_asr",
        "LibriSpeech_116_288045_000040000_000045000_en_asr",
    ]
    first, second = rows
    for row in rows:
        assert check_cache_row(row) is row
        assert (row["lang"], row["task"], row["tgt_lang"]) == ("en", "asr", "")
        assert row["wav_path"].endswith("mp3/116/288045/288045.mp3")
    assert (first["start_time"], first["end_time"]) == (0.5, 20.0)
    # Lower-cased, whitespace collapsed, and timed from the span's start.
    assert first["text_ctc"] == "hello world second sentence"
    assert first["text"].startswith("<0.00> hello world<3.50>")
    assert first["text_prev"] == "<na>"
    # The next span is conditioned on the words of the one before it.
    assert second["text_prev"] == "hello world second sentence"


def test_a_speaker_without_mp3_chapters_yields_nothing(corpus):
    assert list(LibriSpeechBuilder().iter_rows(corpus, "train")) == []


def test_a_chapter_missing_a_file_is_logged_and_skipped(corpus):
    chapter = corpus / "LibriSpeech" / "mp3" / "116" / "288045"
    (chapter / "116-288045.sents.trans.txt").unlink()
    failures = io.StringIO()

    rows = list(LibriSpeechBuilder().iter_rows(corpus, "dev", failures=failures))

    assert rows == []
    record = json.loads(failures.getvalue())
    assert record["utt_id"] == "LibriSpeech_116_288045"
    assert "116-288045.sents.trans.txt" in record["error"]


def test_limit_stops_after_that_many_rows(corpus):
    rows = list(LibriSpeechBuilder().iter_rows(corpus, "dev", limit=1))
    assert len(rows) == 1


def test_an_archive_is_fetched_unpacked_and_removed_once(monkeypatch, tmp_path):
    from egs3.owsm_v4_clean.esp2_s2t.dataset.sub_datasets.librispeech import (
        builder as module,
    )

    calls = []

    def fake_download(url, archive, resume=False):
        calls.append((url, resume))
        archive.write_bytes(b"archive")

    monkeypatch.setattr(module, "download_url", fake_download)
    monkeypatch.setattr(module, "extract_targz", lambda archive, dest: None)
    url = "https://example.com/12/dev-clean.tar.gz"

    LibriSpeechBuilder._fetch_and_extract(url, tmp_path)
    LibriSpeechBuilder._fetch_and_extract(url, tmp_path)

    assert calls == [(url, True)]
    assert (tmp_path / ".dev-clean.tar.gz.extracted").is_file()
    assert not (tmp_path / "dev-clean.tar.gz").exists()


def test_a_failed_download_leaves_no_marker(monkeypatch, tmp_path):
    from egs3.owsm_v4_clean.esp2_s2t.dataset.sub_datasets.librispeech import (
        builder as module,
    )

    def failing_download(url, archive, resume=False):
        raise OSError("connection reset")

    monkeypatch.setattr(module, "download_url", failing_download)

    with pytest.raises(OSError, match="connection reset"):
        LibriSpeechBuilder._fetch_and_extract(
            "https://example.com/12/dev-clean.tar.gz", tmp_path
        )
    assert not (tmp_path / ".dev-clean.tar.gz.extracted").exists()
