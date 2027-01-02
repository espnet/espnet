import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastdtw")
pytest.importorskip("pysptk")
pytest.importorskip("pyworld")

UTT_IDS = ["utt1", "utt2", "utt10", "utt11"]


def _write_wavs(root, scale):
    """Write one file per utterance with its own F0, and a wav.scp."""
    root.mkdir()
    time = np.arange(4000) / 16000
    with open(root / "wav.scp", "w") as f:
        for i, utt_id in enumerate(UTT_IDS):
            f0 = (100 + 50 * i) * scale
            wav = sum(np.sin(2 * np.pi * f0 * k * time) / k for k in range(1, 10))
            sf.write(root / f"{utt_id}.wav", 0.1 * wav, 16000)
            f.write(f"{utt_id} {root}/{utt_id}.wav\n")


def _run(name, gen, gt, outdir):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            f"egs2.TEMPLATE.asr1.pyscripts.utils.evaluate_{name}",
            gen,
            gt,
            "--nj",
            "2",
            "--outdir",
            outdir,
        ],
        capture_output=True,
        text=True,
    )


@pytest.mark.execution_timeout(60)
@pytest.mark.parametrize("gen", ["utt11_test/wav.scp", "utt11_test"])
def test_f0_of_each_utterance_uses_its_own_reference(tmp_path, gen):
    _write_wavs(tmp_path / "utt11_test", 1.1)
    _write_wavs(tmp_path / "gt", 1.0)

    result = _run("f0", tmp_path / gen, tmp_path / "gt/wav.scp", tmp_path / "out")

    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "out/utt2log_f0_rmse").read_text().splitlines()
    scores = dict(line.split() for line in lines)
    assert sorted(scores) == sorted(UTT_IDS)
    for score in scores.values():
        assert float(score) == pytest.approx(np.log(1.1), abs=0.01)


@pytest.mark.execution_timeout(60)
@pytest.mark.parametrize("name", ["mcd", "f0", "semitone", "vuv"])
def test_failed_worker_stops_the_evaluation(tmp_path, name):
    _write_wavs(tmp_path / "gen", 1.1)
    _write_wavs(tmp_path / "gt", 1.0)
    # Only the second worker reads the broken file
    (tmp_path / "gen/utt2.wav").write_text("not audio")

    result = _run(name, tmp_path / "gen", tmp_path / "gt", tmp_path / "out")

    assert result.returncode != 0
    assert "Evaluation failed" in result.stderr
    assert not (tmp_path / "out").exists()
