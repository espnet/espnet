"""Unit tests for the MELD recipe's builder-internal logic.

test_dataset.py already covers the end-to-end build() -> MELDDataset path
with _convert_clips mocked out; these cover the pure helpers that path does
not exercise directly: id normalization, source-root resolution across its
priority order, the download/unpack staging logic (with extract_targz and
download_url mocked, so no network and no real archive are needed).
"""

from pathlib import Path

import pytest

from egs3.meld.esp2_cls.dataset import builder


def test_normalize_speaker_replaces_non_alnum_runs_with_one_underscore():
    assert builder._normalize_speaker("Monica Geller!!") == "Monica_Geller"
    assert builder._normalize_speaker("  leading") == "leading"


def test_utterance_id_assembles_every_field_in_order():
    row = {
        "Speaker": "Phoebe Buffay",
        "Dialogue_ID": "110",
        "Utterance_ID": "7",
        "Season": "6",
        "Episode": "11",
    }

    assert (
        builder._utterance_id(row, "valid")
        == "Phoebe_Buffay-dia110-utt7-sea6-epi11-valid"
    )


def test_iter_source_candidates_tries_the_explicit_dir_first(tmp_path, monkeypatch):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    explicit = tmp_path / "explicit"

    candidates = list(builder._iter_source_candidates(tmp_path, explicit))

    assert candidates[0] == explicit


def test_iter_source_candidates_checks_the_env_var_before_the_download_dir(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(str(builder._CFG["source_env_var"]), "/env/meld")

    candidates = list(builder._iter_source_candidates(tmp_path, None))

    assert str(candidates[0]) == "/env/meld"
    assert candidates[1] == tmp_path / builder._CFG["dataset_path"]


def _write_valid_source(root: Path) -> None:
    metadata = root / builder._CFG["metadata_subdir"]
    audio = root / builder._CFG["audio_subdir"]
    for split, spec in builder._CFG["splits"].items():
        metadata.mkdir(parents=True, exist_ok=True)
        (metadata / spec["csv_name"]).write_text("Speaker\n")
        (audio / spec["audio_subdir"]).mkdir(parents=True, exist_ok=True)


def test_missing_source_entries_lists_every_absent_csv_and_clip_dir(tmp_path):
    missing = builder._missing_source_entries(tmp_path)

    # 3 splits, 2 required entries each (csv + clip directory).
    assert len(missing) == 2 * len(builder._CFG["splits"])


def test_missing_source_entries_is_empty_once_every_split_is_present(tmp_path):
    _write_valid_source(tmp_path)

    assert builder._missing_source_entries(tmp_path) == []


def test_resolve_source_root_returns_the_first_complete_candidate(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    _write_valid_source(tmp_path / builder._CFG["dataset_path"])

    resolved = builder._resolve_source_root(tmp_path)

    assert resolved == tmp_path / builder._CFG["dataset_path"]


def test_resolve_source_root_raises_with_every_location_it_checked(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)

    with pytest.raises(FileNotFoundError) as excinfo:
        builder._resolve_source_root(tmp_path)

    assert str(tmp_path / builder._CFG["dataset_path"]) in str(excinfo.value)


def test_resolve_data_root_defaults_to_the_recipe_data_dir(tmp_path, monkeypatch):
    monkeypatch.delenv(str(builder._CFG["output_env_var"]), raising=False)

    assert builder.resolve_data_root(tmp_path) == tmp_path / builder._CFG["data_path"]


def test_resolve_data_root_prefers_the_output_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv(str(builder._CFG["output_env_var"]), "/scratch/meld_out")

    assert str(builder.resolve_data_root(tmp_path)) == "/scratch/meld_out"


def test_resolve_download_root_never_requires_the_corpus_to_exist(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)

    # Nothing under tmp_path exists yet; this still returns a path, not an error.
    assert (
        builder._resolve_download_root(tmp_path)
        == tmp_path / builder._CFG["dataset_path"]
    )


def test_move_first_existing_moves_the_first_candidate_that_exists(tmp_path):
    missing = tmp_path / "missing"
    present = tmp_path / "present"
    present.write_text("data")
    target = tmp_path / "target" / "out.txt"

    builder._move_first_existing([missing, present], target)

    assert target.read_text() == "data"
    assert not present.exists()


def test_move_first_existing_raises_when_no_candidate_exists(tmp_path):
    with pytest.raises(RuntimeError, match="missing from the MELD archive"):
        builder._move_first_existing([tmp_path / "a", tmp_path / "b"], tmp_path / "out")


def test_download_archive_falls_back_to_the_second_url_on_failure(
    tmp_path, monkeypatch
):
    import urllib.error

    destination = tmp_path / builder._CFG["archive_name"]
    attempts = []

    def fake_download(url, part, **_kwargs):
        attempts.append(url)
        if len(attempts) == 1:
            raise urllib.error.URLError("unreachable")
        Path(part).write_bytes(b"archive")

    monkeypatch.setattr(builder, "download_url", fake_download)

    builder._download_archive(destination)

    assert len(attempts) == 2
    assert destination.read_bytes() == b"archive"
    assert not destination.with_suffix(destination.suffix + ".part").exists()


def test_download_archive_raises_when_every_url_fails(tmp_path, monkeypatch):
    import urllib.error

    def always_fails(url, part, **_kwargs):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(builder, "download_url", always_fails)

    with pytest.raises(RuntimeError, match="every configured URL"):
        builder._download_archive(tmp_path / builder._CFG["archive_name"])


def _fake_extract_targz(archive, destination, **_kwargs):
    """Stand in for extract_targz: lay out exactly what each call site expects."""
    archive = Path(archive)
    destination = Path(destination)
    if archive.name == "MELD.Raw.tar.gz":
        raw = destination / "MELD.Raw"
        for name in ("dev.tar.gz", "test.tar.gz", "train.tar.gz"):
            (raw / name).parent.mkdir(parents=True, exist_ok=True)
            (raw / name).touch()
        return
    # One of the three split sub-archives.
    mapping = {
        "dev.tar.gz": "dev_splits_complete",
        "test.tar.gz": "output_repeated_splits_test",
        "train.tar.gz": "train_splits",
    }
    extracted = mapping[archive.name]
    clip_dir = destination / extracted
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "clip1.mp4").touch()
    raw = archive.parent
    csv_name = {
        "dev.tar.gz": "dev_sent_emo.csv",
        "test.tar.gz": "test_sent_emo.csv",
        "train.tar.gz": "train_sent_emo.csv",
    }[archive.name]
    (raw / csv_name).write_text("Speaker\n")


def test_build_source_layout_renames_splits_and_collects_csvs(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "extract_targz", _fake_extract_targz)
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()

    builder._build_source_layout(staging_dir, tmp_path / "MELD.Raw.tar.gz")

    audio_dir = staging_dir / builder._CFG["audio_subdir"]
    assert (audio_dir / "train" / "clip1.mp4").is_file()
    assert (audio_dir / "valid" / "clip1.mp4").is_file()
    assert (audio_dir / "test" / "clip1.mp4").is_file()
    metadata_dir = staging_dir / builder._CFG["metadata_subdir"]
    assert (metadata_dir / "train_sent_emo.csv").is_file()
    assert (metadata_dir / "valid_sent_emo.csv").is_file()
    assert (metadata_dir / "test_sent_emo.csv").is_file()


def test_unpack_archive_leaves_source_root_untouched_on_a_clean_run(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(builder, "extract_targz", _fake_extract_targz)
    source_root = tmp_path / "source"
    source_root.mkdir()
    archive = tmp_path / "MELD.Raw.tar.gz"
    archive.touch()

    builder._unpack_archive(source_root, archive)

    assert builder._missing_source_entries(source_root) == []
    assert not (source_root / builder.STAGING_DIRNAME).exists()
