# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Codec reconstruction compatibility and public WaveRVQ recipe checks."""

import argparse
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from espnet2.bin.gan_codec_inference import AudioCoding
from espnet2.gan_codec.dac.dac import DAC
from espnet2.gan_codec.encodec.encodec import Encodec
from espnet2.gan_codec.espnet_model import ESPnetGANCodecModel
from espnet2.gan_codec.funcodec.funcodec import FunCodec
from espnet2.gan_codec.soundstream.soundstream import SoundStream
from espnet2.tasks.gan_codec import GANCodecTask
from test.espnet2.gan_codec.test_funcodec import (
    make_discriminator_args,
    make_generator_args,
)
from test.espnet2.gan_codec.test_wavervq_codec import RecordingDiscriminator
from test.espnet2.gan_codec.test_wavervq_generator import generator_args

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "egs2/TEMPLATE/codec1/codec.sh"
MINI_AN4_RECIPE = ROOT / "egs2/mini_an4/codec1"


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("cls", [SoundStream, Encodec, DAC])
def test_baseline_reconstruction_and_cli(cls):
    params = generator_args()
    params.pop("sample_rate")
    params.pop("quantizer_n_iter")
    params.pop("quantizer_codebook_dim")
    if cls is DAC:
        params.update(codebook_dim=2)
    with ExitStack() as stack:
        for module, name in [
            ("soundstream.soundstream", "SoundStreamDiscriminator"),
            ("encodec.encodec", "EncodecDiscriminator"),
            ("dac.dac", "DACDiscriminator"),
        ]:
            stack.enter_context(
                patch(
                    "espnet2.gan_codec." + module + "." + name, RecordingDiscriminator
                )
            )
        codec = cls(
            sampling_rate=120,
            generator_params=params,
            use_dual_decoder=False,
            use_mel_loss=False,
        ).eval()
    model = ESPnetGANCodecModel(codec).eval()
    audio = torch.randn(1, 1, 33)
    with torch.no_grad():
        padded = torch.nn.functional.pad(audio, (0, 3))
        expected = model.decode(model.encode(padded, target_bw=-1))[..., :33]
        torch.testing.assert_close(model.reconstruct(audio, target_bw=-1), expected)
        with pytest.raises(ValueError, match="non-iterative"):
            model.reconstruct(audio, target_iter=0)
    args = argparse.Namespace(use_preprocessor=False)
    with patch(
        "espnet2.bin.gan_codec_inference.GANCodecTask.build_model_from_file",
        return_value=(model, args),
    ):
        for iterations in (None, 1):
            coding = AudioCoding(target_bandwidth=-1, target_iter=iterations)
            output = coding(audio.view(-1), reconstruct_only=True)
            torch.testing.assert_close(output["resyn_audio"], expected.view(-1))
        for iterations in (0, 3):
            with pytest.raises(ValueError, match="non-iterative"):
                AudioCoding(target_iter=iterations)
        with pytest.raises(ValueError, match="non-iterative"):
            coding(audio, decode_conf={"target_iter": 0})


def test_funcodec_keeps_standard_inference_and_rejects_reconstruction_only():
    codec = FunCodec(
        sampling_rate=120,
        generator_params=make_generator_args(audio_normalize=True),
        discriminator_params=make_discriminator_args(),
        use_mel_loss=False,
    )
    model = ESPnetGANCodecModel(codec).eval()
    args = argparse.Namespace(use_preprocessor=False)
    with patch(
        "espnet2.bin.gan_codec_inference.GANCodecTask.build_model_from_file",
        return_value=(model, args),
    ):
        coding = AudioCoding()
    audio = torch.randn(128)
    output = coding(audio)
    assert output["codes"].numel() > 0
    assert output["resyn_audio"].shape == audio.shape
    for inputs in (audio, audio.unsqueeze(0)):
        with pytest.raises(NotImplementedError, match="FunCodec.*reconstruct_only"):
            coding(inputs, reconstruct_only=True)


def test_mini_an4_wavervq_configuration_builds_the_registered_codec():
    config = yaml.safe_load(
        (MINI_AN4_RECIPE / "conf/train_wavervq_debug.yaml").read_text()
    )
    config["model_conf"] = {}
    with torch.device("meta"):
        model = GANCodecTask.build_model(argparse.Namespace(**config))
    info = model.meta_info()
    assert config["codec"] == "wavervq_soundstream"
    assert info["fs"] == 16000
    assert info["frame_shift"] == 320
    assert info["num_streams"] == 4
    assert info["code_size_per_stream"] == [16] * 4


def test_mini_an4_accepts_inference_conditions_before_running_stages():
    result = subprocess.run(
        [
            "bash",
            "./run.sh",
            "--target_iters",
            "1 2",
            "--target_bandwidths",
            "-1 3",
            "--help",
        ],
        cwd=MINI_AN4_RECIPE,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout + result.stderr
    assert "--target_iters" in result.stdout + result.stderr


def test_shell_conditions_are_distinct_and_default_is_unchanged():
    # Exercise the production helper only; do not execute pipeline stages.
    functions = PIPELINE.read_text().split("SECONDS=0", 1)[0]
    script = """
for bw in 3 6; do
for iter in 1 3; do
    codec_inference_condition base "$bw" "$iter"
    printf '%s %s\\n' "$inference_tag" "${condition_args% }"
done
done
codec_inference_condition base default default
printf '%s %s\\n' "$inference_tag" "${condition_args% }"
codec_inference_condition base default 0
"""
    result = subprocess.run(
        ["bash", "-c", functions + script], text=True, capture_output=True
    )
    assert result.returncode == 1
    assert result.stdout.splitlines()[:5] == [
        "base_3kbps_1iters --target_bandwidth 3 --target_iter 1",
        "base_3kbps_3iters --target_bandwidth 3 --target_iter 3",
        "base_6kbps_1iters --target_bandwidth 6 --target_iter 1",
        "base_6kbps_3iters --target_bandwidth 6 --target_iter 3",
        "base ",
    ]
    assert "Invalid target iteration: 0" in result.stdout + result.stderr
