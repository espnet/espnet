"""Tests for `espnet3.bin.speechlm.prepare_audio_lhotse`."""

import numpy as np
import pytest
import soundfile as sf

lhotse = pytest.importorskip("lhotse")

from espnet3.bin.speechlm.prepare_audio_lhotse import main  # noqa: E402


def _write_wav(path, duration_sec=0.5, sample_rate=16000, channels=1):
    num_samples = int(duration_sec * sample_rate)
    if channels == 1:
        audio = np.zeros(num_samples, dtype=np.float32)
    else:
        audio = np.zeros((num_samples, channels), dtype=np.float32)
    sf.write(path, audio, sample_rate)


def test_prepare_audio_lhotse_without_segments_handles_mono_and_stereo(tmp_path):
    mono_wav = tmp_path / "mono.wav"
    stereo_wav = tmp_path / "stereo.wav"
    _write_wav(mono_wav, duration_sec=0.5, sample_rate=16000, channels=1)
    _write_wav(stereo_wav, duration_sec=0.25, sample_rate=8000, channels=2)

    wav_scp = tmp_path / "wav.scp"
    wav_scp.write_text(
        f"rec_mono {mono_wav}\n" "malformed_line\n" f"rec_stereo {stereo_wav}\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "manifests"

    code = main(
        [
            "--wav-scp",
            str(wav_scp),
            "--output-dir",
            str(out_dir),
            "--num-jobs",
            "1",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0

    recordings = lhotse.RecordingSet.from_file(out_dir / "recordings.jsonl.gz")
    cuts = {cut.id: cut for cut in lhotse.CutSet.from_file(out_dir / "cuts.jsonl.gz")}
    assert set(recordings.ids) == {"rec_mono", "rec_stereo"}
    assert set(cuts) == {"rec_mono", "rec_stereo"}
    assert isinstance(cuts["rec_mono"], lhotse.MonoCut)
    assert isinstance(cuts["rec_stereo"], lhotse.MultiCut)
    assert cuts["rec_mono"].duration == pytest.approx(0.5)
    assert cuts["rec_stereo"].duration == pytest.approx(0.25)


def test_prepare_audio_lhotse_with_segments_skips_invalid_and_truncates(tmp_path):
    wav_path = tmp_path / "audio.wav"
    _write_wav(wav_path, duration_sec=1.0, sample_rate=16000, channels=1)

    wav_scp = tmp_path / "wav.scp"
    wav_scp.write_text(f"rec1 {wav_path}\n", encoding="utf-8")

    segments = tmp_path / "segments"
    segments.write_text(
        "\n".join(
            [
                "seg_ok rec1 0.1 0.6",
                "seg_trunc rec1 0.7 1.5",
                "bad_fields rec1 0.1",
                "bad_num rec1 x y",
                "neg_start rec1 -0.1 0.2",
                "rev_bounds rec1 0.5 0.5",
                "missing_rec rec_missing 0.0 0.5",
                "past_end rec1 1.2 1.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "segmented"

    code = main(
        [
            "--wav-scp",
            str(wav_scp),
            "--segments",
            str(segments),
            "--output-dir",
            str(out_dir),
            "--num-jobs",
            "1",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0

    cuts = {cut.id: cut for cut in lhotse.CutSet.from_file(out_dir / "cuts.jsonl.gz")}
    assert set(cuts) == {"seg_ok", "seg_trunc"}
    assert cuts["seg_ok"].start == pytest.approx(0.1)
    assert cuts["seg_ok"].duration == pytest.approx(0.5)
    assert cuts["seg_trunc"].start == pytest.approx(0.7)
    assert cuts["seg_trunc"].duration == pytest.approx(0.3)


def test_prepare_audio_lhotse_error_cases(tmp_path):
    empty_scp = tmp_path / "empty.scp"
    empty_scp.write_text("\nonly_one_column\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--num-jobs must be at least 1"):
        main(
            [
                "--wav-scp",
                str(empty_scp),
                "--output-dir",
                str(tmp_path / "out_bad_jobs"),
                "--num-jobs",
                "0",
            ]
        )

    with pytest.raises(ValueError, match="No valid recordings found"):
        main(
            [
                "--wav-scp",
                str(empty_scp),
                "--output-dir",
                str(tmp_path / "out_empty"),
                "--num-jobs",
                "1",
            ]
        )

    missing_scp = tmp_path / "missing.scp"
    missing_scp.write_text(
        f"rec1 {tmp_path / 'does_not_exist.wav'}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="No recordings could be processed"):
        main(
            [
                "--wav-scp",
                str(missing_scp),
                "--output-dir",
                str(tmp_path / "out_missing"),
                "--num-jobs",
                "1",
            ]
        )

    valid_wav = tmp_path / "valid.wav"
    _write_wav(valid_wav, duration_sec=0.5)
    valid_scp = tmp_path / "valid.scp"
    valid_scp.write_text(f"rec1 {valid_wav}\n", encoding="utf-8")
    bad_segments = tmp_path / "bad_segments"
    bad_segments.write_text("bad_seg rec_unknown 0.0 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid segments found"):
        main(
            [
                "--wav-scp",
                str(valid_scp),
                "--segments",
                str(bad_segments),
                "--output-dir",
                str(tmp_path / "out_bad_seg"),
                "--num-jobs",
                "1",
            ]
        )
