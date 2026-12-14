"""Test the format_wav_scp utility."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile

ROOT = Path(__file__).resolve().parents[3]
UTILS = ROOT / "egs2/TEMPLATE/asr1/pyscripts/utils"


@pytest.mark.parametrize("audio_format", ["wav", "wav.ark", "omniio"])
def test_format_missing_waveform(tmp_path, audio_format):
    """Missing references survive formatting beside real audio in both modes."""
    waveform = tmp_path / "input.wav"
    soundfile.write(waveform, np.zeros(160), 16000)
    scp = tmp_path / "wav.scp"
    scp.write_text(f"missing None\npresent {waveform}\n")
    output = tmp_path / "formatted"
    subprocess.run(
        [
            sys.executable,
            str(UTILS.parent / "audio/format_wav_scp.py"),
            "--audio-format",
            audio_format,
            str(scp),
            str(output),
        ],
        check=True,
    )
    assert (output / "wav.scp").read_text().startswith("missing None\npresent ")
    assert (output / "utt2num_samples").read_text() == "missing 0\npresent 160\n"


def test_format_skips_empty_vad_as_flac(tmp_path):
    waveform = tmp_path / "input.wav"
    soundfile.write(waveform, np.zeros(160), 16000)
    scp = tmp_path / "wav.scp"
    scp.write_text(f"empty {waveform}\nspeech {waveform}\n")
    vad_scp = tmp_path / "vad.scp"
    vad_scp.write_text("empty \nspeech 0.0:0.005\n")
    output = tmp_path / "formatted"

    result = subprocess.run(
        [
            sys.executable,
            str(UTILS.parent / "audio/format_wav_scp.py"),
            "--vad_based_trim",
            str(vad_scp),
            "--audio-format",
            "flac",
            str(scp),
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "WARNING" in result.stderr
    assert "VAD trimming left no samples for empty" in result.stderr
    assert not (output / "empty.flac").exists()
    utt, audio_path = (output / "wav.scp").read_text().strip().split(maxsplit=1)
    assert utt == "speech"
    assert (output / "utt2num_samples").read_text() == "speech 80\n"
    trimmed, rate = soundfile.read(audio_path)
    assert len(trimmed) == 80
    assert rate == 16000
