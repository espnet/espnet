"""egs2/frontia_vad_v1/diar1/local/vad_data_utils.py: VAD data directories."""

import importlib.util
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[3] / "egs2/frontia_vad_v1/diar1/local"
_spec = importlib.util.spec_from_file_location(
    "vad_data_utils", LOCAL / "vad_data_utils.py"
)
vad_data_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vad_data_utils)


def _read(out, name):
    return (out / name).read_text().splitlines()


def test_merge_and_clip_intervals():
    merged = vad_data_utils.merge_intervals([(2, 3), (0, 1), (1, 1.5), (3, 3)])
    assert merged == [(0, 1.5), (2, 3)]
    assert vad_data_utils.clip_intervals([(-1, 0.5), (0.8, 2), (3, 4)], 1.0) == [
        (0, 0.5),
        (0.8, 1.0),
    ]


def test_segments_use_the_rounded_times_of_their_ids(tmp_path):
    """0.005-0.015 s is 0-2 cs: written 0.00 0.02, not a zero-length 0.01 0.01."""
    n = vad_data_utils.write_vad_dir(
        tmp_path, {"r": "r.wav"}, {"r": [(0.005, 0.015), (1.0, 2.25)]}
    )
    assert n == 1
    assert _read(tmp_path, "segments") == [
        "r-00000000-00000002 r 0.00 0.02",
        "r-00000100-00000225 r 1.00 2.25",
    ]
    for line in _read(tmp_path, "segments"):
        _, _, start, end = line.split()
        assert float(end) > float(start)
    assert _read(tmp_path, "utt2spk") == [
        "r-00000000-00000002 r",
        "r-00000100-00000225 r",
    ]


def test_a_recording_without_speech_at_10_ms_is_skipped(tmp_path):
    """wav.scp lists only recordings that keep a segment."""
    n = vad_data_utils.write_vad_dir(
        tmp_path,
        {"short": "a.wav", "none": "b.wav", "speech": "c.wav", "missing": "d.wav"},
        {"short": [(0.001, 0.004)], "none": [], "speech": [(0.5, 1.0)]},
    )
    assert n == 1
    assert _read(tmp_path, "wav.scp") == ["speech c.wav"]
    recordings = {line.split()[1] for line in _read(tmp_path, "segments")}
    assert recordings == {"speech"}
