"""Tests for the optional ESPnet3 split and overlap reports."""

import json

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
    assert set(row) == {"speaker", "gender", "duration_s", "audio_sha256", "text"}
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
    assert row == {"text": "one two"}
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


def test_build_row_does_not_guess_a_sample_rate_or_compare_empty_audio():
    with pytest.raises(ValueError, match="sample_rate"):
        build_row(Recipe(np.ones(10)), 0)
    with pytest.raises(ValueError, match="Empty audio"):
        build_row(Recipe((16000, np.array([]))), 0)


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
        "speaker": {"clips": 2, "of": 4, "pct": 50.0},
        "transcript": {"clips": 1, "of": 4, "pct": 25.0},
        "audio": {"clips": 1, "of": 4, "pct": 25.0},
        "distinct_speakers": 3,
        "distinct_speakers_in_train": 1,
    }


@pytest.mark.parametrize(
    "missing", [[], [{}], [{"speaker": " "}], [{"speaker": "a"}, {}]]
)
def test_missing_fields_are_not_reported_as_zero_overlap(missing):
    complete = [{"speaker": "a", "text": "hi", "audio_sha256": "x"}]
    for evaluation, training in ((missing, complete), (complete, missing)):
        overlap = calculate_overlap(evaluation, training)
        for key in ("speaker", "transcript", "audio", "distinct_speakers_in_train"):
            assert overlap[key] is None
    summary = describe_split(missing)
    assert summary["clips"] == len(missing)
    for key in ("speakers", "gender", "words", "unique_words", "hours", "durations"):
        assert summary[key] is None


def test_missing_metadata_does_not_disable_other_checks():
    evaluation = [{"text": "hello", "gender": "F", "duration_s": 3600}]
    result = calculate_overlap(evaluation, [{"text": "world"}])
    assert result["speaker"] is None and result["audio"] is None
    assert result["transcript"] == {"clips": 0, "of": 1, "pct": 0.0}
    assert describe_split(evaluation)["gender"]["F"] == {"hours": 1, "speakers": None}
    assert calculate_overlap([{"text": " "}], evaluation)["transcript"] is None
