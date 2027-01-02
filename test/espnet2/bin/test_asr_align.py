"""Tests for asr_align.py."""

import string
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pytest
import torch

from espnet2.bin.asr_align import (
    CTCSegmentation,
    CTCSegmentationTask,
    ctc_align,
    get_parser,
    main,
)
from espnet2.tasks.asr import ASRTask


def test_get_parser():
    """Check the parser."""
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    """Run main(·) once."""
    with pytest.raises(SystemExit):
        main()


@pytest.fixture()
def token_list(tmp_path: Path):
    """Obtain a test file with a list of tokens."""
    with (tmp_path / "tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in string.ascii_letters:
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "tokens.txt"


@pytest.fixture()
def asr_config_file(tmp_path: Path, token_list):
    """Obtain ASR config file for test."""
    # Write default configuration file
    ASRTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "asr"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--decoder",
            "rnn",
        ]
    )
    return tmp_path / "asr" / "config.yaml"


@pytest.mark.execution_timeout(5)
def test_CTCSegmentation(asr_config_file):
    """Test CTC segmentation.

    Note that due to the random vector that is given to the CTC segmentation function,
    there is a small chance that this test might randomly fail. If this ever happens,
    use the test file test_utils/ctc_align_test.wav instead, or a fixed test vector.
    """

    num_samples = 100000
    fs = 16000
    # text includes:
    #   one blank line
    #   kaldi-style utterance names
    #   one char not included in char list
    text = (
        "\n"
        "utt_a HOTELS\n"
        "utt_b HOLIDAY'S STRATEGY\n"
        "utt_c ASSETS\n"
        "utt_d PROPERTY MANAGEMENT\n"
    )
    # speech either from the test audio file or random
    speech = np.random.randn(num_samples)
    aligner = CTCSegmentation(
        asr_train_config=asr_config_file,
        fs=fs,
        kaldi_style_text=True,
        min_window_size=10,
    )
    segments = aligner(speech, text, fs=fs)
    # check segments
    assert isinstance(segments, CTCSegmentationTask)
    kaldi_text = str(segments)
    first_line = kaldi_text.splitlines()[0]
    assert "utt_a" == first_line.split(" ")[0]
    start, end, score = segments.segments[0]
    assert start > 0.0
    assert start < (num_samples / fs)
    assert end >= start
    assert score < 0.0
    # check options and align with "classic" text converter
    option_dict = {
        "fs": 16000,
        "time_stamps": "fixed",
        "samples_to_frames_ratio": 512,
        "min_window_size": 100,
        "max_window_size": 20000,
        "set_blank": 0,
        "scoring_length": 10,
        "replace_spaces_with_blanks": True,
        "gratis_blank": True,
        "kaldi_style_text": False,
        "text_converter": "classic",
    }
    aligner.set_config(**option_dict)
    assert aligner.warned_about_misconfiguration
    text = ["HOTELS", "HOLIDAY'S STRATEGY", "ASSETS", "PROPERTY MANAGEMENT"]
    segments = aligner(speech, text, name="foo")
    segments_str = str(segments)
    first_line = segments_str.splitlines()[0]
    assert "foo_0000" == first_line.split(" ")[0]
    # test the ratio estimation (result: 509)
    ratio = aligner.estimate_samples_to_frames_ratio()
    assert 500 <= ratio <= 520


def test_the_script_writes_a_segments_file(asr_config_file, tmp_path):
    """The path a recipe takes: `ctc_align(**vars(args))`, to a file.

    The library is tested above; this is the other half - reading the audio
    and the text, and writing the `segments` format out - which is shared
    with `espnet2.bin.s2t_align` and so has one implementation.
    """
    audio = Path(__file__).parents[3] / "test_utils" / "ctc_align_test.wav"
    text = tmp_path / "text.txt"
    text.write_text("utt1 THE SALE OF THE HOTELS\nutt2 ON PROPERTY MANAGEMENT\n")
    out = tmp_path / "segments"

    with text.open() as t, out.open("w") as o:
        ctc_align(
            log_level="ERROR",
            asr_train_config=asr_config_file,
            asr_model_file=None,
            audio=audio,
            text=t,
            output=o,
            min_window_size=10,
        )

    lines = out.read_text().splitlines()
    assert len(lines) == 2
    for line, name in zip(lines, ["utt1", "utt2"]):
        utt, recording, start, end, score, *words = line.split()
        assert utt == name
        assert recording == "ctc_align_test"
        assert 0.0 <= float(start) <= float(end)
        assert float(score) < 0.0
        assert words[0] == "THE" if name == "utt1" else words[0] == "ON"


@pytest.mark.parametrize("array", [np.zeros, torch.zeros])
def test_alignment_resamples_to_the_model_rate(asr_config_file, monkeypatch, array):
    aligner = CTCSegmentation(asr_train_config=asr_config_file, min_window_size=10)
    seen = []

    def get_lpz(speech):
        seen.append(len(speech))
        n_tokens = len(aligner.token_list)
        return np.full((100, n_tokens), -np.log(n_tokens), dtype=np.float32)

    monkeypatch.setattr(aligner, "get_lpz", get_lpz)

    segments = aligner(array(24000), "utt_a A\n", fs=24000)
    assert segments.config.index_duration == pytest.approx(0.01)
    aligner(array(16000), "utt_a A\n")
    assert seen == [16000, 16000]
