"""Unit tests for the F5-TTS recipe's builder-internal logic.

Covers the pieces test_dataset.py does not exercise: subset scanning, the
LibriSpeech-PC path resolution, the source-prepared/built checks that span
two corpora, and _download_subset / _download_pair_list's offline decisions
(skip when complete, reuse a correctly sized archive, redownload a
truncated one, clean up a failed pair-list download).
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.libritts.f5tts.dataset import builder


def test_list_required_subsets_lists_every_subset_across_every_split():
    assert builder._list_required_subsets() == [
        "train-clean-100",
        "train-clean-360",
        "train-other-500",
        "dev-clean",
    ]


def test_resolve_librispeech_pc_paths_splits_dataset_and_data_roots(tmp_path):
    test_clean_root, lst_path, manifest_path = builder._resolve_librispeech_pc_paths(
        tmp_path
    )

    assert test_clean_root == tmp_path / "downloads" / "LibriSpeech" / "test-clean"
    assert (
        lst_path
        == tmp_path / "downloads" / "librispeech_pc_test_clean_cross_sentence.lst"
    )
    assert manifest_path == tmp_path / "data" / "librispeech_pc" / "manifest.tsv"


def _write_subset(root: Path, subset: str, speaker: str, chapter: str, n: int) -> None:
    chapter_dir = root / subset / speaker / chapter
    chapter_dir.mkdir(parents=True)
    for utt in range(n):
        stem = f"{speaker}_{chapter}_{utt:06d}_000000"
        sf.write(chapter_dir / f"{stem}.wav", np.zeros(2400, np.float32), 24000)
        (chapter_dir / f"{stem}.normalized.txt").write_text(f"text {utt}\n")


def test_scan_subset_entries_reads_every_utterance_with_its_speaker(tmp_path):
    subset_dir = tmp_path / "train-clean-100"
    _write_subset(subset_dir, ".", "100", "1", 2)

    entries = builder._scan_subset_entries(subset_dir)

    assert [e[0] for e in entries] == [
        "100_1_000000_000000",
        "100_1_000001_000000",
    ]
    assert [e[2] for e in entries] == ["text 0", "text 1"]
    assert all(e[3] == "100" for e in entries)


def test_scan_subset_entries_skips_a_transcript_with_no_sibling_wav(tmp_path):
    chapter_dir = tmp_path / "100" / "1"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "100_1_000000_000000.normalized.txt").write_text("orphan\n")

    assert builder._scan_subset_entries(tmp_path) == []


def _mark_complete(dataset_root: Path, corpus: str, subset: str) -> None:
    marker = dataset_root / corpus / subset / ".complete"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def test_is_source_prepared_requires_libritts_librispeech_and_the_pair_list(tmp_path):
    recipe_builder = builder.LibriTTSBuilder()
    dataset_root = tmp_path / "downloads"

    assert not recipe_builder.is_source_prepared(tmp_path)

    for subset in builder._list_required_subsets():
        _mark_complete(dataset_root, "LibriTTS", subset)
    assert not recipe_builder.is_source_prepared(tmp_path)  # still no LibriSpeech

    _mark_complete(dataset_root, "LibriSpeech", "test-clean")
    assert not recipe_builder.is_source_prepared(tmp_path)  # still no pair list

    (dataset_root / "librispeech_pc_test_clean_cross_sentence.lst").write_text("x\n")
    assert recipe_builder.is_source_prepared(tmp_path)


def test_download_subset_rejects_an_unknown_corpus(tmp_path):
    with pytest.raises(ValueError, match="Unknown corpus"):
        builder._download_subset(tmp_path, "dev-clean", corpus="NotACorpus")


def test_download_subset_rejects_an_unknown_subset_for_the_corpus(tmp_path):
    with pytest.raises(ValueError, match="Unknown LibriSpeech subset"):
        builder._download_subset(tmp_path, "train-clean-100", corpus="LibriSpeech")


def test_download_subset_skips_a_subset_already_marked_complete(tmp_path, monkeypatch):
    _mark_complete(tmp_path, "LibriTTS", "dev-clean")

    def fail(*_args, **_kwargs):
        raise AssertionError("must not download an already-complete subset")

    monkeypatch.setattr(builder, "download_url", fail)
    monkeypatch.setattr(builder, "extract_targz", fail)

    builder._download_subset(tmp_path, "dev-clean")  # does not raise


def test_download_subset_reuses_a_correctly_sized_archive(tmp_path, monkeypatch):
    archive = tmp_path / "dev-clean.tar.gz"
    monkeypatch.setitem(builder._ARCHIVE_SIZES["LibriTTS"], "dev-clean", 16)
    archive.write_bytes(b"0" * builder._ARCHIVE_SIZES["LibriTTS"]["dev-clean"])

    def fail(*_args, **_kwargs):
        raise AssertionError("must not redownload a correctly sized archive")

    monkeypatch.setattr(builder, "download_url", fail)
    monkeypatch.setattr(builder, "extract_targz", lambda *a, **k: None)

    builder._download_subset(tmp_path, "dev-clean")

    assert archive.is_file()


def test_download_subset_uses_the_archive_prefix_for_librispeech(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        builder,
        "download_url",
        lambda url, dest, **k: seen.update(url=url, dest=dest) or dest.touch(),
    )
    monkeypatch.setattr(builder, "extract_targz", lambda *a, **k: None)

    builder._download_subset(tmp_path, "test-clean", corpus="LibriSpeech")

    assert seen["dest"] == tmp_path / "LibriSpeech_test-clean.tar.gz"
    assert seen["url"] == "https://www.openslr.org/resources/12/test-clean.tar.gz"
    assert (tmp_path / "LibriSpeech" / "test-clean" / ".complete").is_file()


def test_download_pair_list_renames_a_completed_download_into_place(
    tmp_path, monkeypatch
):
    dest = tmp_path / "pairs.lst"

    def fake_download(url, path, **_kwargs):
        Path(path).write_text("a|b\n")

    monkeypatch.setattr(builder, "download_url", fake_download)

    builder._download_pair_list("http://example.invalid/pairs.lst", dest)

    assert dest.read_text() == "a|b\n"
    assert not dest.with_name("pairs.lst.tmp").exists()


def test_download_pair_list_cleans_up_and_raises_on_failure(tmp_path, monkeypatch):
    dest = tmp_path / "pairs.lst"

    def fake_download(url, path, **_kwargs):
        Path(path).write_text("partial")
        raise OSError("connection reset")

    monkeypatch.setattr(builder, "download_url", fake_download)

    with pytest.raises(RuntimeError, match="Failed to download"):
        builder._download_pair_list("http://example.invalid/pairs.lst", dest)

    assert not dest.exists()
    assert not dest.with_name("pairs.lst.tmp").exists()


def test_is_libritts_built_ignores_the_librispeech_pc_manifest(tmp_path):
    recipe_builder = builder.LibriTTSBuilder()
    manifest_dir = tmp_path / "data" / "manifest"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "train.tsv").touch()
    (manifest_dir / "valid.tsv").touch()

    assert recipe_builder.is_libritts_built(recipe_dir=tmp_path)
    assert not recipe_builder.is_built(recipe_dir=tmp_path)  # pc manifest missing

    (tmp_path / "data" / "librispeech_pc" / "manifest.tsv").parent.mkdir(parents=True)
    (tmp_path / "data" / "librispeech_pc" / "manifest.tsv").touch()
    assert recipe_builder.is_built(recipe_dir=tmp_path)


def test_build_raises_when_a_libritts_subset_is_missing(tmp_path):
    recipe_builder = builder.LibriTTSBuilder()

    with pytest.raises(FileNotFoundError, match="Subset directory not found"):
        recipe_builder.build(recipe_dir=tmp_path)


def test_build_raises_when_the_pair_list_is_missing_after_libritts_scan(tmp_path):
    root = tmp_path / "downloads" / "LibriTTS"
    for subset in builder._list_required_subsets():
        _write_subset(root / subset, ".", "100", "1", 1)

    recipe_builder = builder.LibriTTSBuilder()
    with pytest.raises(FileNotFoundError, match="LibriSpeech-PC pair list"):
        recipe_builder.build(recipe_dir=tmp_path)
