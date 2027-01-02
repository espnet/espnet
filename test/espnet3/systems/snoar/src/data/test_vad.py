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
