import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastdtw")
pytest.importorskip("pysptk")
pytest.importorskip("pyworld")


@pytest.mark.execution_timeout(60)
@pytest.mark.parametrize("suffix", ["", "_gen"])
@pytest.mark.parametrize("gen_dir", ["gen", "utt11_test"])
def test_utterance_id_inside_another_id(tmp_path, suffix, gen_dir):
    # utt1 is also the beginning of utt10 and utt11, and utt11_test contains an ID
    utt_ids = ["utt1", "utt2", "utt10", "utt11"]
    time = np.arange(4000) / 16000
    for i, utt_id in enumerate(utt_ids):
        f0 = 100 + 50 * i
        for name, scale in (
            (f"gt/{utt_id}", 1.0),
            (f"{gen_dir}/{utt_id}{suffix}", 1.1),
        ):
            wav = sum(
                np.sin(2 * np.pi * f0 * scale * k * time) / k for k in range(1, 10)
            )
            path = tmp_path / f"{name}.wav"
            path.parent.mkdir(exist_ok=True)
            sf.write(path, 0.1 * wav, 16000)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "egs2.TEMPLATE.asr1.pyscripts.utils.evaluate_f0",
            tmp_path / gen_dir,
            tmp_path / "gt",
            "--nj",
            "1",
            "--outdir",
            tmp_path,
        ],
        check=True,
    )

    lines = (tmp_path / "utt2log_f0_rmse").read_text().splitlines()
    scores = dict(line.split() for line in lines)
    assert sorted(scores) == sorted(utt_ids)
    # Every utterance is compared with its own reference
    for score in scores.values():
        assert float(score) == pytest.approx(np.log(1.1), abs=0.01)
