"""Unit tests for the ESC-50 recipe's builder-internal logic.

No network and no real ESC-50 download are needed: the source-root search,
metadata parsing/splitting, and manifest writing are all exercised against a
tiny synthetic corpus staged under ``tmp_path``. ``_convert_clips`` (which
shells out to ffmpeg via ``AudioConversionRunner``) is mocked out so
``build()`` can be tested without ffmpeg installed.
"""

from pathlib import Path

import pytest

from egs3.esc50.esp2_cls.dataset import builder


def _write_metadata(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "filename,fold,target,category,esc10,src_file,take"
    lines = [header]
    for row in rows:
        lines.append(
            ",".join(
                str(row.get(key, ""))
                for key in (
                    "filename",
                    "fold",
                    "target",
                    "category",
                    "esc10",
                    "src_file",
                    "take",
                )
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_valid_source(root: Path, filenames: list[str]) -> None:
    (root / builder._CFG["audio_subdir"]).mkdir(parents=True, exist_ok=True)
    for name in filenames:
        (root / builder._CFG["audio_subdir"] / name).touch()
    _write_metadata(
        root / builder._CFG["metadata_path"],
        [
            {
                "filename": name,
                "fold": str((i % 5) + 1),
                "target": i,
                "category": f"class{(i % 5) + 1}",
                "esc10": "True",
                "src_file": i,
                "take": "A",
            }
            for i, name in enumerate(filenames)
        ],
    )


def _touch_destinations(conversions: list[tuple[Path, Path]], data_root: Path) -> None:
    """Stand in for ``_convert_clips``: create each destination, converting nothing.

    ``is_built()`` now checks that every manifest-referenced WAV exists, so a
    stub that skips conversion entirely (as a bare no-op would) leaves
    ``is_built()`` false after ``build()``, which these tests do not exercise.
    """
    for _source, destination in conversions:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.touch()


def test_iter_source_candidates_tries_the_explicit_dir_first(tmp_path, monkeypatch):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    explicit = tmp_path / "explicit"

    candidates = list(builder._iter_source_candidates(tmp_path, explicit))

    assert candidates[0] == explicit


def test_iter_source_candidates_checks_the_env_var_before_the_download_dir(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(str(builder._CFG["source_env_var"]), "/env/esc50")

    candidates = [str(c) for c in builder._iter_source_candidates(tmp_path, None)]

    assert candidates[0] == "/env/esc50"
    assert candidates[1] == str(tmp_path / builder._CFG["dataset_path"])


def test_missing_source_entries_lists_both_the_metadata_and_audio_dir(tmp_path):
    assert builder._missing_source_entries(tmp_path) == [
        str(tmp_path / builder._CFG["metadata_path"]),
        str(tmp_path / builder._CFG["audio_subdir"]),
    ]


def test_missing_source_entries_is_empty_once_both_exist(tmp_path):
    _write_valid_source(tmp_path, ["1-100-A-0.wav"])

    assert builder._missing_source_entries(tmp_path) == []


def test_resolve_source_root_raises_with_every_location_it_checked(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)

    with pytest.raises(FileNotFoundError) as excinfo:
        builder._resolve_source_root(tmp_path)

    assert str(tmp_path / builder._CFG["dataset_path"]) in str(excinfo.value)


def test_resolve_fold_defaults_when_the_env_var_is_unset(monkeypatch):
    monkeypatch.delenv(str(builder._CFG["fold_env_var"]), raising=False)

    assert builder._resolve_fold() == str(builder._CFG["default_fold"])


def test_resolve_fold_reads_the_configured_env_var(monkeypatch):
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "3")

    assert builder._resolve_fold() == "3"


def test_resolve_data_root_nests_under_the_resolved_fold(tmp_path, monkeypatch):
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "2")

    assert builder.resolve_data_root(tmp_path) == (
        tmp_path / builder._CFG["data_path"] / "fold2"
    )


def test_read_metadata_sorts_rows_by_filename(tmp_path):
    path = tmp_path / "esc50.csv"
    _write_metadata(
        path,
        [
            {"filename": "z.wav", "fold": "1", "target": 0, "category": "dog"},
            {"filename": "a.wav", "fold": "1", "target": 1, "category": "cat"},
        ],
    )

    rows = builder._read_metadata(path)

    assert [row["filename"] for row in rows] == ["a.wav", "z.wav"]


def test_read_metadata_raises_on_an_empty_csv(tmp_path):
    path = tmp_path / "esc50.csv"
    path.write_text("filename,fold,target,category\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="No rows found"):
        builder._read_metadata(path)


def test_split_rows_holds_out_one_fold_for_both_valid_and_test(monkeypatch):
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "2")
    rows = [
        {"filename": f"{i}.wav", "fold": str(fold), "category": "dog"}
        for i, fold in enumerate([1, 2, 2, 3])
    ]

    splits = builder._split_rows(rows)

    assert [row["fold"] for row in splits["train"]] == ["1", "3"]
    assert splits["valid"] == splits["test"]
    assert [row["fold"] for row in splits["valid"]] == ["2", "2"]


def test_split_rows_raises_when_the_configured_fold_has_no_clip(monkeypatch):
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "9")
    rows = [{"filename": "a.wav", "fold": "1", "category": "dog"}]

    with pytest.raises(RuntimeError, match="No clip found for fold=9"):
        builder._split_rows(rows)


def test_is_source_prepared_and_is_built_reflect_the_filesystem(tmp_path, monkeypatch):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "1")
    recipe_builder = builder.ESC50Builder()

    assert not recipe_builder.is_source_prepared(recipe_dir=tmp_path)
    assert not recipe_builder.is_built(recipe_dir=tmp_path)

    filenames = [f"{i}-100-A-{i}.wav" for i in range(5)]
    _write_valid_source(tmp_path / "downloads", filenames)
    assert recipe_builder.is_source_prepared(recipe_dir=tmp_path)
    assert not recipe_builder.is_built(recipe_dir=tmp_path)  # build() not run yet


def test_build_writes_one_manifest_per_split_with_tab_separated_fields(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "1")
    monkeypatch.setattr(builder, "_convert_clips", _touch_destinations)

    filenames = [f"{i}-100-A-{i}.wav" for i in range(5)]  # folds 1..5, one clip each
    _write_valid_source(tmp_path / "downloads", filenames)

    recipe_builder = builder.ESC50Builder()
    recipe_builder.build(recipe_dir=tmp_path)

    assert recipe_builder.is_built(recipe_dir=tmp_path)
    data_root = builder.resolve_data_root(tmp_path)
    test_manifest = (data_root / builder._CFG["manifest_paths"]["test"]).read_text(
        encoding="utf-8"
    )
    lines = test_manifest.strip().splitlines()
    assert len(lines) == 1  # one clip in fold 1
    utt_id, wav_path, label = lines[0].split("\t")
    assert utt_id == "0-100-A-0"
    assert label == "class1"
    assert wav_path.endswith(f"{utt_id}.wav")

    train_manifest = (data_root / builder._CFG["manifest_paths"]["train"]).read_text(
        encoding="utf-8"
    )
    assert len(train_manifest.strip().splitlines()) == 4  # the other four folds


def test_is_built_is_false_when_a_manifest_wav_is_missing(tmp_path, monkeypatch):
    """is_built() checks the shared converted WAVs, not just the manifests.

    All five folds write into one WAV directory; a concurrent fold's
    incomplete run (or a clip removed after the fact) must not let a later
    fold accept a manifest whose audio no longer exists.
    """
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "1")
    monkeypatch.setattr(builder, "_convert_clips", _touch_destinations)

    filenames = [f"{i}-100-A-{i}.wav" for i in range(5)]
    _write_valid_source(tmp_path / "downloads", filenames)

    recipe_builder = builder.ESC50Builder()
    recipe_builder.build(recipe_dir=tmp_path)
    assert recipe_builder.is_built(recipe_dir=tmp_path)

    data_root = builder.resolve_data_root(tmp_path)
    test_manifest = (data_root / builder._CFG["manifest_paths"]["test"]).read_text(
        encoding="utf-8"
    )
    _, wav_path, _ = test_manifest.strip().splitlines()[0].split("\t")
    Path(wav_path).unlink()

    assert not recipe_builder.is_built(recipe_dir=tmp_path)


def test_build_raises_when_a_metadata_clip_is_missing_from_the_audio_dir(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(str(builder._CFG["source_env_var"]), raising=False)
    monkeypatch.setenv(str(builder._CFG["fold_env_var"]), "1")
    monkeypatch.setattr(builder, "_convert_clips", _touch_destinations)

    source = tmp_path / "downloads"
    _write_valid_source(source, ["1-100-A-0.wav"])
    # Metadata references a second (train-fold) clip never written to audio/,
    # so the train split - processed before valid/test - hits it directly.
    _write_metadata(
        source / builder._CFG["metadata_path"],
        [
            {"filename": "1-100-A-0.wav", "fold": "1", "category": "dog"},
            {"filename": "missing.wav", "fold": "2", "category": "cat"},
        ],
    )

    with pytest.raises(RuntimeError, match="listed in the metadata are missing"):
        builder.ESC50Builder().build(recipe_dir=tmp_path)
