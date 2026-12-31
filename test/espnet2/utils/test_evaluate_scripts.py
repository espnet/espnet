import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastdtw")
pytest.importorskip("pysptk")
pytest.importorskip("pyworld")


@pytest.mark.execution_timeout(60)
@pytest.mark.parametrize("name", ["mcd", "f0", "semitone", "vuv"])
def test_failed_worker_stops_the_evaluation(tmp_path, name):
    # utt2 is scored by the second worker and has no reference
    for path in ("gen/utt1", "gen/utt2", "gt/utt1", "gt/utt3"):
        path = tmp_path / f"{path}.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(path, 0.1 * np.sin(2 * np.pi * 200 * np.arange(4000) / 16000), 16000)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            f"egs2.TEMPLATE.asr1.pyscripts.utils.evaluate_{name}",
            tmp_path / "gen",
            tmp_path / "gt",
            "--nj",
            "2",
            "--outdir",
            tmp_path / "out",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Expected one reference file" in result.stderr
    assert not (tmp_path / "out").exists()
