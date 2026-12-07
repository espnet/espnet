"""Unit tests for the LibriTTS codec recipe's builder-internal logic.

test_dataset.py already covers the end-to-end builder.build() ->
LibriTTSCodecDataset path; these focus on pieces that path does not
exercise on its own: subset scanning, the source-prepared check, and
_download_subset's offline decisions (skip when complete, reuse a
correctly sized archive, redownload a truncated one).
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.libritts.esp2_codec.dataset import builder


def test_required_subsets_lists_every_subset_across_every_split():
    subsets = builder._required_subsets()

    assert subsets == [
        "train-clean-100",
        "train-clean-360",
        "train-other-500",
        "dev-clean",
        "test-clean",
    ]


def _write_subset(root: Path, subset: str, speaker: str, chapter: str, n: int) -> Path:
    chapter_dir = root / subset / speaker / chapter
    chapter_dir.mkdir(parents=True)
    for utt in range(n):
        stem = f"{speaker}_{chapter}_{utt:06d}_000000"
        sf.write(chapter_dir / f"{stem}.wav", np.zeros(2400, np.float32), 24000)
        (chapter_dir / f"{stem}.normalized.txt").write_text(f"text {utt}\n")
    return chapter_dir


def test_scan_subset_entries_reads_every_utterance_with_its_speaker(tmp_path):
    subset_dir = tmp_path / "train-clean-100"
    _write_subset(subset_dir, ".", "100", "1", 2)

    entries = builder._scan_subset_entries(subset_dir)

    assert [e[0] for e in entries] == [
        "100-1-000000-000000",
        "100-1-000001-000000",
    ]
    assert all(e[1].is_file() for e in entries)
    assert [e[2] for e in entries] == ["text 0", "text 1"]
    assert all(e[3] == "100" for e in entries)


def test_scan_subset_entries_skips_a_transcript_with_no_sibling_wav(tmp_path):
    chapter_dir = tmp_path / "100" / "1"
    chapter_dir.mkdir(parents=True)
    (chapter_dir / "100_1_000000_000000.normalized.txt").write_text("orphan\n")

    assert builder._scan_subset_entries(tmp_path) == []


def test_scan_subset_entries_skips_a_blank_transcript(tmp_path):
    chapter_dir = tmp_path / "100" / "1"
    chapter_dir.mkdir(parents=True)
    stem = "100_1_000000_000000"
    sf.write(chapter_dir / f"{stem}.wav", np.zeros(100, np.float32), 24000)
    (chapter_dir / f"{stem}.normalized.txt").write_text("   \n")

    assert builder._scan_subset_entries(tmp_path) == []


def test_is_source_prepared_requires_every_required_subset_marked_complete(tmp_path):
    recipe_builder = builder.LibriTTSBuilder()
    root = tmp_path / "downloads" / "LibriTTS"

    assert not recipe_builder.is_source_prepared(tmp_path)

    for subset in builder._required_subsets():
        (root / subset).mkdir(parents=True)
        (root / subset / ".complete").touch()
        # Still incomplete until every required subset has its marker.
        complete_so_far = subset == builder._required_subsets()[-1]
        assert recipe_builder.is_source_prepared(tmp_path) == complete_so_far


def test_is_source_prepared_ignores_an_extracted_but_unmarked_subset(tmp_path):
    recipe_builder = builder.LibriTTSBuilder()
    root = tmp_path / "downloads" / "LibriTTS"
    for subset in builder._required_subsets():
        (root / subset).mkdir(parents=True)

    # Directories exist (an interrupted extraction could leave exactly this),
    # but none carries its .complete marker.
    assert not recipe_builder.is_source_prepared(tmp_path)


def test_download_subset_rejects_an_unknown_subset(tmp_path):
    with pytest.raises(ValueError, match="Unknown LibriTTS subset"):
        builder._download_subset(tmp_path, "not-a-real-subset")


def test_download_subset_skips_a_subset_already_marked_complete(tmp_path, monkeypatch):
    marker = tmp_path / "LibriTTS" / "dev-clean" / ".complete"
    marker.parent.mkdir(parents=True)
    marker.touch()

    def fail(*_args, **_kwargs):
        raise AssertionError("must not download an already-complete subset")

    monkeypatch.setattr(builder, "download_url", fail)
    monkeypatch.setattr(builder, "extract_targz", fail)

    builder._download_subset(tmp_path, "dev-clean")  # does not raise


def test_download_subset_reuses_a_correctly_sized_archive(tmp_path, monkeypatch):
    monkeypatch.setitem(builder._ARCHIVE_SIZES, "dev-clean", 16)
    archive = tmp_path / "dev-clean.tar.gz"
    archive.write_bytes(b"0" * builder._ARCHIVE_SIZES["dev-clean"])

    monkeypatch.setattr(
        builder,
        "download_url",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not redownload a correctly sized archive")
        ),
    )
    monkeypatch.setattr(builder, "extract_targz", lambda *a, **k: None)

    builder._download_subset(tmp_path, "dev-clean")

    assert archive.is_file()  # kept, not deleted, since it was reused


def test_download_subset_redownloads_a_truncated_archive(tmp_path, monkeypatch):
    archive = tmp_path / "dev-clean.tar.gz"
    archive.write_bytes(b"0" * 10)  # far short of the expected size

    downloaded = []
    monkeypatch.setattr(
        builder, "download_url", lambda url, dest, **k: downloaded.append(dest)
    )
    monkeypatch.setattr(builder, "extract_targz", lambda *a, **k: None)

    builder._download_subset(tmp_path, "dev-clean")

    assert downloaded == [archive]


def test_download_subset_removes_the_archive_when_asked(tmp_path, monkeypatch):
    archive = tmp_path / "dev-clean.tar.gz"
    monkeypatch.setattr(builder, "download_url", lambda url, dest, **k: dest.touch())
    monkeypatch.setattr(builder, "extract_targz", lambda *a, **k: None)

    builder._download_subset(tmp_path, "dev-clean", remove_archive=True)

    assert not archive.exists()
    assert (tmp_path / "LibriTTS" / "dev-clean" / ".complete").is_file()


def test_build_assigns_the_same_speaker_id_to_the_same_speaker_everywhere(tmp_path):
    root = tmp_path / "downloads" / "LibriTTS"
    _write_subset(root / "train-clean-100", ".", "100", "1", 1)
    _write_subset(root / "train-clean-360", ".", "100", "2", 1)
    _write_subset(root / "train-other-500", ".", "200", "1", 1)
    _write_subset(root / "dev-clean", ".", "300", "1", 1)
    _write_subset(root / "test-clean", ".", "300", "1", 1)

    recipe_builder = builder.LibriTTSBuilder()
    recipe_builder.build(recipe_dir=tmp_path)

    assert recipe_builder.is_built(recipe_dir=tmp_path)
    train_rows = (tmp_path / "data" / "manifest" / "train.tsv").read_text().splitlines()
    assert len(train_rows) == 3  # train-clean-100, train-clean-360, train-other-500
    assigned_ids_by_speaker: dict[str, set] = {}
    for row in train_rows:
        fields = row.split("\t")
        raw_speaker = fields[0].split("-")[0]
        assigned_ids_by_speaker.setdefault(raw_speaker, set()).add(fields[3])
    # Speaker 100 appears in both train-clean-100 and train-clean-360, and
    # must get the same assigned id both times, not one dict entry per row.
    assert len(assigned_ids_by_speaker["100"]) == 1
    # A different raw speaker must not collide onto the same assigned id.
    assert assigned_ids_by_speaker["100"] != assigned_ids_by_speaker["200"]
    # The shared speaker 300 across dev-clean and test-clean also gets one id.
    dev_sid = (
        (tmp_path / "data" / "manifest" / "valid.tsv")
        .read_text()
        .strip()
        .split("\t")[3]
    )
    test_sid = (
        (tmp_path / "data" / "manifest" / "test.tsv").read_text().strip().split("\t")[3]
    )
    assert dev_sid == test_sid


def test_build_raises_when_a_configured_subset_is_missing(tmp_path):
    recipe_builder = builder.LibriTTSBuilder()

    with pytest.raises(FileNotFoundError, match="Subset directory not found"):
        recipe_builder.build(recipe_dir=tmp_path)
