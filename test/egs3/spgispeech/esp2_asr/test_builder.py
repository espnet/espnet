"""Unit tests for the SPGISpeech recipe's pure builder helpers.

These do not touch the network or a real SPGISpeech download: they only
exercise path resolution and record validation against files staged under
``tmp_path``, mirroring the pattern in test/egs3/voxceleb/esp2_spk/test_builder.py.
"""

import pytest

from egs3.spgispeech.esp2_asr.dataset import builder


def _make_valid_source(root):
    """Create the minimal SPGISpeech tree ``_is_valid_source_root`` accepts."""
    (root / "train.csv").write_text("wav_filename,transcript\n")
    (root / "val.csv").write_text("wav_filename,transcript\n")
    (root / "spgispeech" / "train").mkdir(parents=True)
    (root / "spgispeech" / "val").mkdir(parents=True)


def test_is_valid_source_root_requires_both_csvs_and_both_audio_dirs(tmp_path):
    assert not builder._is_valid_source_root(tmp_path)

    _make_valid_source(tmp_path)
    assert builder._is_valid_source_root(tmp_path)


def test_is_valid_source_root_rejects_a_missing_csv(tmp_path):
    _make_valid_source(tmp_path)
    (tmp_path / "val.csv").unlink()

    assert not builder._is_valid_source_root(tmp_path)


def test_is_valid_source_root_rejects_a_missing_audio_dir(tmp_path):
    _make_valid_source(tmp_path)
    (tmp_path / "spgispeech" / "val").rmdir()

    assert not builder._is_valid_source_root(tmp_path)


def test_is_valid_source_root_rejects_a_file_instead_of_a_directory(tmp_path):
    target = tmp_path / "not_a_dir"
    target.touch()

    assert not builder._is_valid_source_root(target)


def test_iter_source_candidates_tries_the_explicit_dir_first(tmp_path):
    explicit = tmp_path / "explicit"
    candidates = list(builder.iter_source_candidates(tmp_path, explicit))

    assert candidates[0] == explicit


def test_iter_source_candidates_falls_back_to_the_recipe_download_dir(tmp_path):
    candidates = list(builder.iter_source_candidates(tmp_path, None))

    assert candidates[0] == tmp_path / "download" / "spgispeech"


def test_iter_source_candidates_checks_the_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("SPGISPEECH", "/env/spgispeech")

    candidates = [str(c) for c in builder.iter_source_candidates(tmp_path, None)]

    assert "/env/spgispeech" in candidates


def test_resolve_source_root_prefers_the_explicit_dir_when_it_is_valid(tmp_path):
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    _make_valid_source(explicit)
    # The recipe-local download dir also exists, but must not win.
    fallback = tmp_path / "download" / "spgispeech"
    fallback.mkdir(parents=True)
    _make_valid_source(fallback)

    resolved = builder.resolve_source_root(tmp_path, source_dir=explicit)

    assert resolved == explicit.resolve()


def test_resolve_source_root_raises_with_every_location_it_checked(
    tmp_path, monkeypatch
):
    # A host that has SPGISPEECH set to a real corpus must not short-circuit
    # the "nothing found" case this test checks.
    monkeypatch.delenv("SPGISPEECH", raising=False)
    with pytest.raises(FileNotFoundError) as excinfo:
        builder.resolve_source_root(tmp_path)

    message = str(excinfo.value)
    assert str(tmp_path / "download" / "spgispeech") in message
    assert "SPGISPEECH" in message


def test_call_supported_drops_keywords_the_function_does_not_accept():
    def fn(a, b=2):
        return a + b

    assert builder._call_supported(fn, a=1, b=5, c=100) == 6


def test_call_supported_passes_everything_through_a_variadic_function():
    def fn(**kwargs):
        return kwargs

    assert builder._call_supported(fn, a=1, b=2) == {"a": 1, "b": 2}


def test_audio_path_prefers_the_first_matching_known_key():
    record = {"text": "hello", "audio_path": "a.wav", "path": "b.wav"}

    assert builder._audio_path(record) == "a.wav"


def test_audio_path_recognizes_a_pipe_terminated_sph2pipe_command():
    record = {"segment_path": "sph2pipe -f wav in.sph |"}

    assert builder._audio_path(record) == "sph2pipe -f wav in.sph |"


def test_audio_path_raises_when_nothing_looks_like_an_audio_path():
    with pytest.raises(RuntimeError, match="Could not locate an audio path"):
        builder._audio_path({"text": "hello", "duration": 1.5})


def test_hf_cache_root_is_none_when_the_cache_is_disabled(tmp_path):
    assert builder._hf_cache_root(tmp_path, None) is None
    assert builder._hf_cache_root(tmp_path, {"enabled": False}) is None


def test_hf_cache_root_resolves_a_relative_cache_dir_under_the_recipe(tmp_path):
    root = builder._hf_cache_root(tmp_path, {"enabled": True, "cache_dir": "data/hf"})

    assert root == tmp_path / "data" / "hf" / "hf_audio_index"


def test_hf_cache_root_keeps_an_absolute_cache_dir_as_is(tmp_path):
    absolute = tmp_path / "elsewhere"
    root = builder._hf_cache_root(
        tmp_path, {"enabled": True, "cache_dir": str(absolute)}
    )

    assert root == absolute / "hf_audio_index"


def test_validate_spgi_row_accepts_readable_nonsilent_audio(tmp_path):
    import numpy as np
    import soundfile as sf

    path = tmp_path / "u1.wav"
    sf.write(str(path), np.array([0.1, -0.1, 0.2], dtype="float32"), 16000)

    result = builder._validate_spgi_row((0, str(path), "u1", "hello world"))

    assert result == {"ok": True, "row": (0, str(path), "u1", "hello world")}


def test_validate_spgi_row_rejects_an_empty_transcript(tmp_path):
    import numpy as np
    import soundfile as sf

    path = tmp_path / "u1.wav"
    sf.write(str(path), np.array([0.1, -0.1], dtype="float32"), 16000)

    result = builder._validate_spgi_row((0, str(path), "u1", ""))

    assert result["ok"] is False
    assert result["raw_index"] == 0


def test_validate_spgi_row_reports_a_missing_file_without_raising(tmp_path):
    missing = tmp_path / "missing.wav"

    result = builder._validate_spgi_row((3, str(missing), "u3", "hello"))

    assert result["ok"] is False
    assert result["raw_index"] == 3
    assert "error" in result


def test_is_source_prepared_matches_resolve_source_root(tmp_path, monkeypatch):
    # A host that has SPGISPEECH set to a real corpus must not short-circuit
    # the "not prepared yet" case this test checks.
    monkeypatch.delenv("SPGISPEECH", raising=False)
    recipe_builder = builder.SPGISpeechBuilder()

    assert not recipe_builder.is_source_prepared(tmp_path)

    download = tmp_path / "download" / "spgispeech"
    download.mkdir(parents=True)
    _make_valid_source(download)

    assert recipe_builder.is_source_prepared(tmp_path)
