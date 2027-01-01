from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch
import yaml

from espnet2.bin.enh_inference_streaming import (
    SeparateSpeechStreaming,
    get_parser,
    main,
)
from espnet2.tasks.enh import EnhancementTask
from espnet2.utils.yaml_no_alias_safe_dump import yaml_no_alias_safe_dump


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.fixture()
def config_file(tmp_path: Path):
    # Write default configuration file
    base_config = tmp_path / "base.yaml"
    base_config.write_text("criterions: []\n")
    EnhancementTask.main(
        cmd=[
            "--config",
            str(base_config),
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "enh"),
        ]
    )

    with open(tmp_path / "enh" / "config.yaml", "r") as f:
        args = yaml.safe_load(f)

    args.update(
        {
            "encoder": "stft",
            "encoder_conf": {"n_fft": 512, "hop_length": 256},
            "decoder": "stft",
            "decoder_conf": {"n_fft": 512, "hop_length": 256},
            "separator": "skim",
            "separator_conf": {
                "causal": True,
                "seg_overlap": False,
                "num_spk": 2,
                "unit": 128,
                "layer": 2,
            },
        }
    )

    with open(tmp_path / "enh" / "config.yaml", "w") as f:
        yaml_no_alias_safe_dump(args, f, indent=4, sort_keys=False)

    return tmp_path / "enh" / "config.yaml"


@pytest.mark.execution_timeout(10)
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("input_size", [8000, 16000])
def test_SeparateSpeech(
    config_file,
    batch_size,
    input_size,
):
    separate_speech = SeparateSpeechStreaming(
        train_config=config_file,
    )
    wav = torch.rand(batch_size, input_size)
    ilens = torch.LongTensor([input_size])

    speech_sim_chunks = separate_speech.frame(wav)
    output_chunks = [[] for ii in range(separate_speech.num_spk)]

    for chunk in speech_sim_chunks:
        output = separate_speech(chunk)
        for channel in range(separate_speech.num_spk):
            output_chunks[channel].append(output[channel])

    separate_speech.reset()
    _ = [separate_speech.merge(chunks, ilens) for chunks in output_chunks]


def test_separate_speech_rejects_invalid_model_rate():
    with pytest.raises(ValueError, match="model sample rate must be positive"):
        SeparateSpeechStreaming(model_fs=0)


def test_separate_speech_rejects_mismatched_framed_audio(config_file):
    separate_speech = SeparateSpeechStreaming(train_config=config_file, model_fs=8000)
    chunk = separate_speech.frame(torch.rand(1, 1024))[0]

    with pytest.raises(ValueError, match="expects 8000 Hz, got 24000 Hz"):
        separate_speech(chunk, fs=24000)
    assert separate_speech.streaming_states is None
    assert len(separate_speech(chunk, fs=8000)) == separate_speech.num_spk


@pytest.mark.parametrize(
    "fs, num_samples, model_args, expected_samples",
    [
        (16000, 1600, [], 1600),
        (24000, 2401, ["--model_fs", "8k"], 801),
    ],
)
def test_streaming_cli_preserves_source_rate_and_resamples_only_when_requested(
    config_file, tmp_path, monkeypatch, fs, num_samples, model_args, expected_samples
):
    # The saved task default does not establish the training audio rate.
    assert yaml.safe_load(config_file.read_text())["sample_rate"] == 8000
    samples = np.random.default_rng(42).standard_normal(num_samples, dtype=np.float32)
    wav = tmp_path / "input.wav"
    soundfile.write(wav, samples, fs, subtype="FLOAT")
    scp = tmp_path / "wav.scp"
    scp.write_text(f"utt {wav}\n")
    output = tmp_path / "output"
    frame_input_lengths = []
    frame = SeparateSpeechStreaming.frame

    def record_frame_input(self, speech):
        frame_input_lengths.append(speech.size(1))
        return frame(self, speech)

    monkeypatch.setattr(SeparateSpeechStreaming, "frame", record_frame_input)
    main(
        [
            "--output_dir",
            str(output),
            "--fs",
            str(fs),
            "--num_workers",
            "0",
            "--data_path_and_name_and_type",
            f"{scp},speech_mix,sound",
            "--train_config",
            str(config_file),
            *model_args,
        ]
    )

    assert frame_input_lengths == [expected_samples]
    separated = list((output / "wavs").rglob("*.wav"))
    assert len(separated) == 2
    for path in separated:
        assert soundfile.info(path).samplerate == fs
        assert soundfile.info(path).frames == len(samples)
