import numpy as np
import pytest

from espnet3.systems.snoar.src.data.vad import (
    detect_energy_speech,
    find_gaps,
    harvest_noise,
    read_rttm,
)

from ...conftest import FS


def test_gaps_and_labels(tmp_path):
    assert find_gaps([(1.0, 2.0)], 4.0) == [(0.0, 0.9), (2.1, 4.0)]
    assert find_gaps([(0.0, 4.0)], 4.0) == []
    rttm = tmp_path / "a.rttm"
    rttm.write_text("SPEAKER rec0 1 0.50 0.40 <NA> <NA> spk0 <NA> <NA>\n")
    assert read_rttm(rttm) == {"rec0": [(0.5, 0.9)]}
    with pytest.raises(ValueError, match="no recording id"):
        harvest_noise([{"id": "other", "audio": "x", "num_samples": 10}], vad=str(rttm))
    t = np.arange(FS) / FS
    x = np.where((t > 0.3) & (t < 0.6), np.sin(2 * np.pi * 200 * t), 0.001 * np.cos(t))
    ((s0, s1),) = detect_energy_speech(x.astype(np.float32), FS)
    assert s0 == pytest.approx(0.3, abs=0.03) and s1 == pytest.approx(0.6, abs=0.04)


def test_energy_intervals_follow_sample_offsets():
    # A 10 ms hop at 22050 Hz advances by 220 samples, not 220.5.
    fs = 22050
    x = np.zeros(21 * fs, dtype=np.float32)
    x[20 * fs :] = 1.0
    ((start, end),) = detect_energy_speech(x, fs)
    assert 20 - 0.025 <= start <= 20
    assert len(x) - 220 < end * fs <= len(x)
    # The noise pool must stop before the signal, even without a guard margin.
    assert find_gaps([(start, end)], len(x) / fs, margin=0)[0][1] <= 20


def test_energy_keeps_runs_at_min_speech():
    fs = 48000
    x = np.zeros(fs)
    x[6000] = 1.0
    # Two overlapping frames span 1680 samples, exactly 35 ms.
    assert detect_energy_speech(x, fs, min_speech=0.035) == [(0.11, 0.145)]
    assert detect_energy_speech(x, fs, min_speech=1681 / fs) == []


def test_energy_default_keeps_short_bursts():
    # A 50 ms burst activates 8 frames (95 ms); it must stay out of the pool.
    fs = 16000
    x = np.zeros(4 * fs, dtype=np.float32)
    x[2 * fs + 37 : 2 * fs + 837] = 1.0
    assert detect_energy_speech(x, fs) == [(1.98, 2.075)]
    # 7 active frames (85 ms) are still dropped.
    x[2 * fs + 800 :] = 0.0
    assert detect_energy_speech(x, fs) == []


def test_energy_last_frame_stops_at_recording_end():
    fs = 16000
    x = np.zeros(100 * 160 + 400, dtype=np.float32)
    x[fs // 2 :] = 1.0
    ((_, end),) = detect_energy_speech(x, fs)
    assert end == len(x) / fs


@pytest.mark.parametrize("parameter", ["hop", "frame"])
def test_energy_rejects_subsample_windows(parameter):
    with pytest.raises(ValueError, match="at least one sample"):
        detect_energy_speech(np.zeros(FS), FS, **{parameter: 0.5 / FS})
