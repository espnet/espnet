"""Tests for the optional ESPnet3 split and overlap reports."""

import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

from espnet3.components.data.base_dataset import BaseDataset
from espnet3.components.data.data_report import (
    build_row,
    calculate_overlap,
    describe_split,
)
from espnet3.contract import Field
from espnet3.contract.kinds.audio import Audio


class Recipe(BaseDataset):
    fields = (Field("speech", "audio"), Field("text", "text"))

    def __init__(self, speech):
        self.speech = speech

    def __getitem__(self, index):
        return {"speech": self.speech, "text": "Raw Transcript!"}


def test_metadata_is_optional_and_separate_from_training_items():
    class WithMetadata(Recipe):
        def get_metadata(self, index):
            return {"speaker": f"id-{index}", "gender": "F", "path": "private"}

    dataset = WithMetadata(np.zeros(8000))
    row = build_row(dataset, 3, sample_rate=16000)
    assert set(dataset[3]) == {"speech", "text"}
    assert "speech" not in row and "path" not in row
    assert (row["speaker"], row["gender"], row["text"]) == (
        "id-3",
        "F",
        "Raw Transcript!",
    )
    assert row["duration_s"] == 0.5
    assert len(row["audio_sha256"]) == 64
    assert Recipe(None).get_metadata(0) == {}
    published = json.dumps([describe_split([row]), calculate_overlap([row], [row])])
    for value in (row["text"], row["speaker"], row["audio_sha256"], "private"):
        assert value not in published


@pytest.mark.parametrize(
    "labels, expected",
    [([0, 1], {"0", "1"}), ([1, None], {"1", "(empty)"}), ([1, " "], {"1", "(empty)"})],
)
def test_numeric_gender_labels(labels, expected):
    class Labeled(Recipe):
        def get_metadata(self, index):
            return {"gender": labels[index]}

    dataset = Labeled((8000, np.ones(8)))
    rows = [build_row(dataset, i) for i in range(len(labels))]
    assert set(describe_split(rows)["gender"]) == expected


def test_speaker_id_matches_across_label_types():
    class Labeled(Recipe):
        def get_metadata(self, index):
            return {"speaker": [12, "12"][index]}

    dataset = Labeled((8000, np.ones(8)))
    rows = [build_row(dataset, i) for i in range(2)]
    assert describe_split(rows)["speakers"] == 1
    assert calculate_overlap(rows[:1], rows[1:])["speaker"]["pct"] == 100


def test_text_only_items_are_reported_without_audio():
    class TextOnly(BaseDataset):
        fields = (Field("text", "text"),)

        def __getitem__(self, index):
            return {"text": "one two"}

    row = build_row(TextOnly(), 0)
    assert row == {"text": "one two", "index": 0}
    assert describe_split([row])["hours"] is None
    assert calculate_overlap([row], [row])["audio"] is None


def test_fingerprint_uses_native_rate_and_all_decoded_channels(tmp_path):
    pcm = np.arange(160, dtype=np.int16).reshape(80, 2)
    path = tmp_path / "stereo.flac"
    sf.write(path, pcm, 8000)

    def row(speech):
        return build_row(Recipe(speech), 0, sample_rate=16000)

    original = row(path)
    assert original["duration_s"] == 0.01
    assert original == row((8000, pcm)) == row(Audio(pcm.T, 8000))
    changed = pcm.copy()
    changed[-1, 1] += 1
    for other in ((8000, changed), (8000, pcm.T.flatten()), pcm):
        assert row(other)["audio_sha256"] != original["audio_sha256"]
    assert row(torch.from_numpy(pcm)) == row(pcm)


def test_build_row_selects_the_requested_audio():
    class Mixture(BaseDataset):
        fields = (Field("speech_mix", "audio"), Field("speech_ref1", "audio"))

        def __getitem__(self, index):
            return {
                "speech_mix": (8000, np.ones(8000)),
                "speech_ref1": (8000, np.zeros(8000)),
            }

    row = build_row(Mixture(), 0, audio_key="speech_mix")
    assert row["duration_s"] == 1.0
    assert "text" not in row
    assert (
        row["audio_sha256"]
        != build_row(Mixture(), 0, audio_key="speech_ref1")["audio_sha256"]
    )


def test_build_row_does_not_guess_a_sample_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        build_row(Recipe(np.ones(10)), 0)


def test_broken_items_are_counted_and_indices_stay_local(tmp_path):
    broken = tmp_path / "private.wav"
    broken.write_bytes(b"not a waveform")
    rows = [
        build_row(Recipe(value), i)
        for i, value in enumerate(
            [
                broken,
                (8000, np.array([np.inf])),
                (8000, np.array([np.nan])),
                (8000, np.array([])),
                (8000, np.zeros(8)),
                (16000, np.array([0, 32767], dtype=np.int16)),
                (16000, np.array([0, -32768], dtype=np.int16)),
            ],
            start=701,
        )
    ]
    local = {}
    report = describe_split(rows, local_issues=local)
    assert report["clips"] == 7 and report["skipped"] == 4
    assert report["durations"] == describe_split(rows[4:])["durations"]
    for name, indices in {
        "unreadable": [701],
        "non_finite": [702, 703],
        "empty_audio": [704],
        "silent": [705],
        "clipped": [706, 707],
    }.items():
        assert report["quality"][name] == len(indices)
        assert local[name] == indices
    published = json.dumps(report, allow_nan=False)
    assert "private.wav" not in published and "701" not in published
    assert describe_split(rows[:4])["quality"]["silent"] is None
    failed = describe_split(rows[:1])["quality"]
    assert failed["unreadable"] == 1
    assert failed["non_finite"] is None and failed["empty_audio"] is None


def test_read_errors_inside_dataset_and_unrelated_exceptions():
    class Broken(Recipe):
        def __getitem__(self, index):
            raise self.speech

    assert build_row(Broken(FileNotFoundError()), 0)["audio_error"] == "unreadable"
    with pytest.raises(RuntimeError, match="unrelated"):
        build_row(Broken(RuntimeError("unrelated")), 0)
    with pytest.raises(ValueError, match="sample rate"):
        build_row(Recipe((0, np.zeros(2))), 0)


def test_source_format_and_duplicates():
    samples = np.zeros((2, 8), dtype=np.float32)
    bare = build_row(Recipe(samples), 3, sample_rate=16000)
    assert describe_split([bare])["quality"]["source_rate"] is None
    rows = [
        bare,
        build_row(Recipe((16000, samples)), 5),
        build_row(Recipe((8000, samples[0])), 8),
    ]
    local = {}
    quality = describe_split(rows, local_issues=local)["quality"]
    assert quality["source_rate"] == {16000: 1, 8000: 1}
    assert quality["channels"] == {1: 1, 2: 2}
    assert quality["duplicate_audio"] == 1 and local["duplicate_audio"] == [5]
    assert quality["duplicate_text"] == 2 and local["duplicate_text"] == [5, 8]


def test_describe_split():
    rows = [
        {"duration_s": 4, "speaker": "a", "gender": "F", "text": "एक दो"},
        {"duration_s": 5, "speaker": "a", "gender": "F", "text": "एक"},
        {"duration_s": 49, "speaker": "b", "gender": "", "text": ""},
        {"duration_s": 50, "speaker": "c", "gender": "M", "text": "two"},
    ]
    report = describe_split(rows)
    assert (report["clips"], report["hours"], report["speakers"]) == (4, 0.03, 3)
    assert (report["words"], report["unique_words"]) == (4, 3)
    assert report["gender"] == {
        "F": {"hours": 0.0, "speakers": 1},
        "M": {"hours": 0.01, "speakers": 1},
        "(empty)": {"hours": 0.01, "speakers": 1},
    }
    stats = report["durations"]
    assert stats["mean_s"] == stats["median_s"] == 27
    assert stats["min_s"] == 4 and stats["max_s"] == 50
    assert len(stats["bins"]) == 11
    assert {k: v for k, v in stats["bins"].items() if v} == {
        "0-5": 1,
        "5-10": 1,
        "45-50": 1,
        "50+": 1,
    }


@pytest.mark.parametrize("seconds", [-1, float("inf"), float("nan")])
def test_invalid_duration(seconds):
    with pytest.raises(ValueError, match="duration_s"):
        describe_split([{"duration_s": seconds}])


def test_observed_percentiles_and_strict_rate_bounds():
    rows = [{"text": "a" * n, "duration_s": 2} for n in (1, 2, 4, 8, 9)]
    local = {}
    quality = describe_split(rows, local_issues=local)["quality"]
    assert quality["characters_per_second"] == {
        "min": 0.5,
        "p0.1": 0.5,
        "p1": 0.5,
        "p50": 2,
        "p99": 4.5,
        "p99.9": 4.5,
        "max": 4.5,
    }
    assert quality["rate_outliers"] == 2 and local["rate_outliers"] == [0, 4]
    assert quality["text_characters"]["max"] == 9
    assert quality["text_words"]["min"] == 1
    assert quality["duration_s"]["p50"] == 2
    assert (
        describe_split([{"duration_s": 0, "text": ""}])["quality"]["rate_outliers"]
        is None
    )


def test_character_counts_and_script_shares_include_indic_marks():
    pytest.importorskip("fontTools.unicodedata")
    quality = describe_split([{"text": "A कि"}, {"text": " "}])["quality"]
    assert quality["empty_text"] == 1
    assert quality["character_counts"] == {"A": 1, " ": 2, "क": 1, "ि": 1}
    assert quality["script_pct"] == {"Latin": 20, "Devanagari": 40, "Common": 40}


def test_character_counts_without_script_database(monkeypatch):
    monkeypatch.setitem(sys.modules, "fontTools.unicodedata", None)
    quality = describe_split([{"text": "abc"}])["quality"]
    assert quality["script_pct"] is None
    assert quality["character_counts"] == {"a": 1, "b": 1, "c": 1}


def test_vocabulary_counts_repeated_unknown_words():
    result = calculate_overlap([{"text": "a a b b b c"}], [{"text": "a"}])
    assert result["unseen_characters"] == {" ": 5, "b": 3, "c": 1}
    assert result["unknown_words"] == {"count": 4, "of": 6, "pct": 66.67}
    assert result["unknown_word_types"] == {"count": 2, "of": 3, "pct": 66.67}


def test_speaker_balance_uses_total_time_per_speaker():
    rows = [
        {"speaker": "a", "duration_s": 1800},
        {"speaker": "a", "duration_s": 1800},
        {"speaker": "b", "duration_s": 10800},
    ]
    assert describe_split(rows)["quality"]["speaker_balance"] == {
        "min_hours": 1,
        "median_hours": 2,
        "max_hours": 3,
        "largest_pct": 75,
    }


def test_overlap_counts_evaluation_clips_and_compares_verbatim_text():
    training = [
        {"speaker": "a", "text": "Yes!", "audio_sha256": "x"},
        {"speaker": "b", "text": "", "audio_sha256": "y"},
    ]
    evaluation = [
        {"speaker": "a", "text": "yes!", "audio_sha256": "z"},
        {"speaker": "a", "text": "Yes", "audio_sha256": "q"},
        {"speaker": "c", "text": "Yes!", "audio_sha256": "y"},
        {"speaker": "d", "text": "", "audio_sha256": "r"},
    ]
    assert calculate_overlap(evaluation, training * 2) == {
        "warnings": [
            "Training audio matches 1 of 4 evaluation clips.",
            "Training transcripts match 1 of 4 evaluation clips.",
        ],
        "skipped": {"evaluation": 0, "training": 0},
        "speaker": {"clips": 2, "of": 4, "pct": 50.0},
        "transcript": {"clips": 1, "of": 4, "pct": 25.0},
        "audio": {"clips": 1, "of": 4, "pct": 25.0},
        "distinct_speakers": 3,
        "distinct_speakers_in_train": 1,
        "unseen_characters": {"y": 1},
        "unknown_words": {"count": 2, "of": 3, "pct": 66.67},
        "unknown_word_types": {"count": 2, "of": 3, "pct": 66.67},
    }


@pytest.mark.parametrize("retained", [{}, {"text": "other", "speaker": "b"}])
def test_skip_broken_items_in_both_splits(retained):
    good = {"speaker": "a", "text": "one", "audio_sha256": "x", "duration_s": 3600}
    other = {"speaker": "b", "text": "other", "audio_sha256": "y", "duration_s": 1800}
    bad = {"audio_error": "unreadable", **retained}
    evaluation = [good, bad, other]
    training = [bad, good]
    summary = describe_split(evaluation)
    assert (summary["clips"], summary["skipped"], summary["hours"]) == (3, 1, 1.5)
    assert summary["durations"]["median_s"] == 2700
    assert summary["quality"]["speaker_balance"]["largest_pct"] == 66.67
    assert summary["quality"]["unreadable"] == 1
    assert summary["words"] == summary["unique_words"] == 2
    overlap = calculate_overlap(evaluation, training)
    assert overlap["skipped"] == {"evaluation": 1, "training": 1}
    for field in ("audio", "transcript", "speaker"):
        assert overlap[field] == {"clips": 1, "of": 2, "pct": 50.0}
    assert overlap["unknown_words"] == {"count": 1, "of": 2, "pct": 50.0}
    assert calculate_overlap(evaluation, [good])["skipped"] == {
        "evaluation": 1,
        "training": 0,
    }


def test_all_broken_is_unavailable_even_if_text_was_read():
    bad = [{"audio_error": "non_finite", "text": "one", "speaker": "a"}]
    good = [{"text": "one", "speaker": "a", "audio_sha256": "x"}]
    summary = describe_split(bad)
    assert summary["skipped"] == 1 and summary["quality"]["non_finite"] == 1
    assert summary["words"] is None and summary["hours"] is None
    for evaluation, training in ((bad, good), (good, bad)):
        overlap = calculate_overlap(evaluation, training)
        for field in ("audio", "transcript", "speaker", "unknown_words"):
            assert overlap[field] is None


@pytest.mark.parametrize(
    "missing", [[], [{}], [{"speaker": " "}], [{"speaker": "a"}, {}]]
)
def test_missing_fields_are_not_reported_as_zero_overlap(missing):
    complete = [{"speaker": "a", "text": "hi", "audio_sha256": "x"}]
    for evaluation, training in ((missing, complete), (complete, missing)):
        overlap = calculate_overlap(evaluation, training)
        for key in (
            "speaker",
            "transcript",
            "audio",
            "distinct_speakers_in_train",
            "unseen_characters",
            "unknown_words",
            "unknown_word_types",
        ):
            assert overlap[key] is None
    summary = describe_split(missing)
    assert summary["clips"] == len(missing)
    for key in ("speakers", "gender", "words", "unique_words", "hours", "durations"):
        assert summary[key] is None
    assert all(value is None for value in summary["quality"].values())


def test_missing_metadata_does_not_disable_other_checks():
    evaluation = [{"text": "hello", "gender": "F", "duration_s": 3600}]
    result = calculate_overlap(evaluation, [{"text": "world"}])
    assert result["speaker"] is None and result["audio"] is None
    assert result["transcript"] == {"clips": 0, "of": 1, "pct": 0.0}
    assert describe_split(evaluation)["gender"]["F"] == {"hours": 1, "speakers": None}
    assert calculate_overlap([{"text": " "}], evaluation)["transcript"] is None


def test_length_limits_include_normal_rate_extremes(caplog):
    rows = [
        {"index": 701, "duration_s": 0.02, "text": "a" * 208},
        {"index": 702, "duration_s": 40, "text": "ab"},
        {"index": 703, "duration_s": 0.05, "text": "a"},
        {"index": 704, "duration_s": 600, "text": "a" * 8400},
        {"index": 705, "duration_s": 1, "text": "a" * 15},
    ]
    local = {}
    report = describe_split(rows, local_issues=local)
    quality = report["quality"]
    assert local["rate_outliers"] == [701, 702]
    for name, indices in {
        "short_audio": [701, 703],
        "long_audio": [702, 704],
        "short_text": [703],
        "long_text": [704],
    }.items():
        assert local[name] == indices
        assert quality[name] == len(indices)
    assert quality["short_audio_hours"] == pytest.approx(0.07 / 3600)
    assert quality["long_audio_hours"] == pytest.approx(640 / 3600)
    assert len(report["warnings"]) == 4
    assert report["warnings"] == caplog.messages
    assert "701" not in json.dumps(report, allow_nan=False)


def test_ten_extremes_are_local_and_ignore_broken_rows():
    rows = [{"audio_error": "unreadable", "text": "bad"}] + [
        {"duration_s": i, "text": "a" * (15 - i)} for i in range(1, 13)
    ]
    local = {}
    report = describe_split(rows, local_issues=local)
    assert local["shortest_audio"] == [(i, i) for i in range(1, 11)]
    assert local["longest_audio"] == [(i, i) for i in range(12, 2, -1)]
    assert local["shortest_text"] == [(i, 15 - i) for i in range(12, 2, -1)]
    assert local["longest_text"] == [(i, 15 - i) for i in range(1, 11)]
    assert "shortest" not in json.dumps(report)
    assert "longest" not in json.dumps(report)
    describe_split([{"index": 72, "text": "ok"}], local_issues=local)
    assert local["longest_text"] == local["shortest_text"] == [(72, 2)]
    assert local["shortest_audio"] is local["longest_audio"] is None


def test_clean_split_and_shared_speaker_are_quiet(caplog):
    rows = [
        {"duration_s": 0.1, "text": "hi", "speaker": "a"},
        {"duration_s": 30, "text": "a" * 1000, "speaker": "a"},
    ]
    report = describe_split(rows)
    assert report["quality"]["short_audio_hours"] == 0
    assert report["quality"]["long_audio_hours"] == 0
    assert report["warnings"] == []
    assert (
        calculate_overlap(rows, [{"speaker": "a", "text": "other"}])["warnings"] == []
    )
    assert caplog.messages == []
    custom = describe_split(
        rows, min_duration_s=1, max_duration_s=10, min_text_chars=3, max_text_chars=8
    )
    assert len(custom["warnings"]) == 4


def test_warning_messages_expose_only_counts(caplog):
    rows = [
        {"index": 789, "audio_error": "unreadable", "text": "private"},
        {"index": 123, "speaker": "private", "text": "  "},
    ]
    report = describe_split(rows)
    assert report["warnings"] == [
        "Found 1 clip with audio errors.",
        "Found 1 clip with empty transcripts.",
    ]
    good = {"index": 456, "text": "private", "audio_sha256": "private"}
    overlap = calculate_overlap([good], [good])
    assert len(overlap["warnings"]) == 2
    assert caplog.messages == report["warnings"] + overlap["warnings"]
    assert all(record.levelname == "WARNING" for record in caplog.records)
    assert all(
        s not in " ".join(caplog.messages) for s in ("private", "789", "123", "456")
    )


def test_overlap_warns_on_audio_and_unrounded_transcript_share():
    train = [{"text": "match", "audio_sha256": "a"}]
    rows = train + [{"text": "other", "audio_sha256": "b"}] * 19
    assert len(calculate_overlap(rows, train)["warnings"]) == 2
    assert (
        len(calculate_overlap(rows, train, transcript_warning_pct=6)["warnings"]) == 1
    )
    assert calculate_overlap(rows + [{}], train)["warnings"] == []
    # The displayed percentage rounds to 5%, but the exact share is below it.
    overlap = calculate_overlap(train * 50 + rows[1:] * 50 + rows[1:2], train)
    assert overlap["transcript"]["pct"] == 5.0
    assert overlap["warnings"] == [
        "Training audio matches 50 of 1001 evaluation clips."
    ]
    assert (
        calculate_overlap(rows[1:], train, transcript_warning_pct=0)["warnings"] == []
    )


@pytest.mark.parametrize("limit", [-1, 101, float("nan")])
def test_invalid_warning_limits(limit):
    with pytest.raises(ValueError, match="transcript_warning_pct"):
        calculate_overlap([], [], transcript_warning_pct=limit)
    with pytest.raises(ValueError, match="duration"):
        describe_split([], min_duration_s=limit)
    with pytest.raises(ValueError, match="text"):
        describe_split([], min_text_chars=limit, max_text_chars=10)
