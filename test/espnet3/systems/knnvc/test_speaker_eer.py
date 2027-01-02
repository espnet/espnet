"""Tests for the speaker-similarity EER metric."""

import numpy as np
import pytest
import soundfile as sf

from espnet3.systems.knnvc.metrics.speaker_eer import SpeakerEER

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                  | Description                   |
# |--------------------------------------------|-------------------------------|
# | test_separable_scores_give_zero_eer        | Converted speech that is far  |
# |                          | from the speaker, genuine near: EER 0.          |
# | test_interleaved_scores_give_the_chance_level_eer | Converted and genuine   |
# |                          | scores interleaved: EER near its 50% maximum.  |
# | test_trials_are_two_per_conversion         | One label-0 and one label-1     |
# |                          | trial per conversion, scores are cosines.       |
# | test_call_reads_audio_paths_from_scp       | measure's path: SCP files in,   |
# |                          | EER and a score-distribution artifact out.      |
# | test_embedding_is_length_normalized        | Scores are cosines in [-1, 1].  |


class _FakeSpeaker(SpeakerEER):
    """Embed a waveform as its first samples, so tests control the cosines."""

    def _load_model(self):
        return lambda wav: np.asarray(wav, dtype=np.float32)[:4][None]


def _wav(*direction):
    return np.asarray(direction, dtype=np.float32)


ENROLL = _wav(1, 0, 0, 0)


def test_separable_scores_give_zero_eer():
    metric = _FakeSpeaker()
    metric.update(
        wav=[_wav(0, 1, 0, 0)] * 5,  # orthogonal to the speaker
        enroll=[ENROLL] * 5,
        probe=[_wav(1, 0.1, 0, 0)] * 5,  # the speaker
    )
    assert metric.compute() == {"EER": 0.0}


def _at(cosine):
    """A vector whose cosine with ENROLL is ``cosine``."""
    return _wav(cosine, (1 - cosine**2) ** 0.5, 0, 0)


def test_interleaved_scores_give_the_chance_level_eer():
    cosines = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    metric = _FakeSpeaker()
    # Converted and genuine speech draw from the same scores, alternating.
    metric.update(
        wav=[_at(c) for c in cosines[0::2]],
        enroll=[ENROLL] * 4,
        probe=[_at(c) for c in cosines[1::2]],
    )
    assert metric.compute()["EER"] == pytest.approx(50.0, abs=15.0)


def test_trials_are_two_per_conversion():
    metric = _FakeSpeaker()
    metric.update(wav=[_wav(1, 1, 0, 0)], enroll=[ENROLL], probe=[_wav(1, 0, 0, 0)])
    assert metric.labels == [0, 1]
    assert metric.scores == pytest.approx([2**-0.5, 1.0])


def test_embedding_is_length_normalized():
    metric = _FakeSpeaker()
    assert np.linalg.norm(metric._embed(_wav(3, 4, 0, 0))) == pytest.approx(1.0)


def test_call_reads_audio_paths_from_scp(tmp_path):
    names = {"wav": _wav(0, 1, 0, 0), "enroll": ENROLL, "probe": _wav(1, 0.1, 0, 0)}
    data = {}
    for name, samples in names.items():
        path = tmp_path / f"{name}.wav"
        sf.write(path, np.tile(samples, 100), 16000)
        scp = tmp_path / f"{name}.scp"
        scp.write_text(f"utt1 {path}\n")
        data[name] = scp

    class _FromFile(SpeakerEER):
        def _load_model(self):
            return lambda wav: np.asarray(wav, dtype=np.float32)[:4][None]

    result = _FromFile()(data, "test-clean", tmp_path / "out")

    assert result == {"EER": 0.0}
    text = (tmp_path / "out" / "test-clean" / "eer_score_distribution").read_text()
    assert text.startswith("n_trials 2\n") and "genuine" in text
