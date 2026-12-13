"""egs2/TEMPLATE/asr1/pyscripts/utils/convert_rttm.py (the diar1 stage 2/3 step)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "egs2/TEMPLATE/asr1/pyscripts/utils/convert_rttm.py"
)


@pytest.fixture(scope="module")
def convert_rttm_text():
    spec = importlib.util.spec_from_file_location("convert_rttm", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["convert_rttm"] = module  # typeguard looks the module up
    spec.loader.exec_module(module)
    yield module.convert_rttm_text
    sys.modules.pop("convert_rttm", None)


def _write_inputs(tmp_path, wav_entry):
    (tmp_path / "rttm").write_text("SPEAKER rec1 1 0.50 1.00 <NA> <NA> spk1 <NA>\n")
    (tmp_path / "wav.scp").write_text(f"rec1 {wav_entry}\n")


def test_lengths_from_audio(tmp_path, convert_rttm_text):
    wav = tmp_path / "rec1.wav"
    soundfile.write(wav, np.zeros(32000), 16000)
    _write_inputs(tmp_path, wav)
    convert_rttm_text(tmp_path / "rttm", tmp_path / "wav.scp", 16000, tmp_path)
    assert (tmp_path / "espnet_rttm").read_text().splitlines() == [
        "SPEAKER rec1 1 8000 24000 <NA> <NA> spk1 <NA>",
        "END rec1 <NA> <NA> 32000 <NA> <NA> <NA> <NA>",
    ]


def test_lengths_from_utt2num_samples(tmp_path, convert_rttm_text):
    # an omniio entry cannot be opened by soundfile; the length must come from
    # utt2num_samples, which format_wav_scp.sh writes for every audio format
    _write_inputs(tmp_path, "/no/such/blob_0.bin:0:1234")
    (tmp_path / "utt2num_samples").write_text("rec1 32000\n")
    convert_rttm_text(
        tmp_path / "rttm",
        tmp_path / "wav.scp",
        16000,
        tmp_path,
        utt2num_samples_path=tmp_path / "utt2num_samples",
    )
    assert (tmp_path / "espnet_rttm").read_text().splitlines()[-1] == (
        "END rec1 <NA> <NA> 32000 <NA> <NA> <NA> <NA>"
    )


def test_pyannote_speaker_turns(tmp_path, convert_rttm_text):
    # Annotation.write_rttm includes a tenth field for signal lookahead.
    (tmp_path / "rttm").write_text(
        "SPEAKER meeting 1 0.500 1.000 <NA> <NA> alice <NA> <NA>\n"
        "SPEAKER meeting 1 1.000 0.750 <NA> <NA> bob <NA> <NA>\n"
    )
    (tmp_path / "wav.scp").write_text("meeting meeting.wav\n")
    (tmp_path / "utt2num_samples").write_text("meeting 32000\n")
    convert_rttm_text(
        tmp_path / "rttm",
        tmp_path / "wav.scp",
        16000,
        tmp_path,
        utt2num_samples_path=tmp_path / "utt2num_samples",
    )
    assert (tmp_path / "espnet_rttm").read_text().splitlines() == [
        "SPEAKER meeting 1 8000 24000 <NA> <NA> alice <NA>",
        "SPEAKER meeting 1 16000 28000 <NA> <NA> bob <NA>",
        "END meeting <NA> <NA> 32000 <NA> <NA> <NA> <NA>",
    ]


@pytest.mark.parametrize("suffix", ["", " <NA> <NA> <NA>"])
def test_rejects_malformed_turn(tmp_path, convert_rttm_text, suffix):
    (tmp_path / "rttm").write_text(f"SPEAKER rec1 1 0 1 <NA> <NA> spk1{suffix}\n")
    with pytest.raises(ValueError, match="expected 9 or 10 RTTM fields"):
        convert_rttm_text(tmp_path / "rttm", tmp_path / "wav.scp", 16000, tmp_path)
