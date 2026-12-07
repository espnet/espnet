from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch

from espnet2.bin.spk_inference import Speech2Embedding, get_parser, main
from espnet2.tasks.spk import SpeakerTask


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.fixture()
def spk_config_file(tmp_path: Path):
    # Write default configuration file
    SpeakerTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "spk"),
            "--frontend",
            "asteroid_frontend",
            "--spk_num",
            "2",
        ]
    )
    return tmp_path / "spk" / "config.yaml"


@pytest.mark.execution_timeout(5)
def test_Speech2Embedding(spk_config_file):
    speech2embedding = Speech2Embedding(train_config=spk_config_file)
    speech = np.random.randn(1000)
    result = speech2embedding(speech)
    assert isinstance(result, torch.Tensor)


def test_inference_writes_embedding_for_single_waveform(spk_config_file, tmp_path):
    audio_path = tmp_path / "speech.wav"
    soundfile.write(audio_path, np.zeros(16000, dtype=np.float32), 16000)
    wav_scp = tmp_path / "wav.scp"
    wav_scp.write_text(f"speech {audio_path}\n")
    output_dir = tmp_path / "output"

    main(
        [
            "--output_dir",
            str(output_dir),
            "--data_path_and_name_and_type",
            f"{wav_scp},speech,sound",
            "--train_config",
            str(spk_config_file),
            "--num_workers",
            "0",
        ]
    )

    key, embedding_path = (output_dir / "embed.scp").read_text().split()
    assert key == "speech"
    embedding = np.load(embedding_path)
    assert embedding.ndim == 2 and embedding.shape[0] == 1
    assert np.isfinite(embedding).all()
