import string
import sys
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from espnet2.asr.transducer.beam_search_transducer import Hypothesis as TransHypothesis
from espnet2.bin.slu_inference import Speech2Understand, get_parser, main
from espnet2.legacy.nets.beam_search import Hypothesis
from espnet2.tasks.lm import LMTask
from espnet2.tasks.slu import SLUTask


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_get_parser_transducer_conf():
    base = [
        "--output_dir",
        "out",
        "--data_path_and_name_and_type",
        "wav.scp,speech,sound",
    ]
    args = get_parser().parse_args(base)
    assert args.transducer_conf is None

    args = get_parser().parse_args(
        base + ["--transducer_conf", "{search_type: tsd, max_sym_exp: 3}"]
    )
    assert args.transducer_conf == {"search_type": "tsd", "max_sym_exp": 3}


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.fixture()
def token_list(tmp_path: Path):
    with (tmp_path / "tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in string.ascii_letters:
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "tokens.txt"


@pytest.fixture()
def slu_config_file(tmp_path: Path, token_list):
    # Write default configuration file
    SLUTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "slu"),
            "--token_list",
            str(token_list),
            "--transcript_token_list",
            str(token_list),
            "--token_type",
            "char",
        ]
    )
    return tmp_path / "slu" / "config.yaml"


@pytest.mark.execution_timeout(50)
def test_Speech2Understand(slu_config_file):
    speech2understand = Speech2Understand(slu_train_config=slu_config_file, beam_size=1)
    speech = np.random.randn(1000)
    results = speech2understand(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(20)
@pytest.mark.parametrize("transducer_conf, expected", [(None, 3), ({"nbest": 2}, 2)])
def test_Speech2Understand_transducer_nbest(
    monkeypatch, tmp_path, token_list, transducer_conf, expected
):
    # The model builds its training loss, which decoding does not use
    monkeypatch.setitem(sys.modules, "warprnnt_pytorch", Mock())
    cmd = (
        f"--dry_run true --output_dir {tmp_path} --token_list {token_list} "
        "--token_type char --encoder_conf hidden_size=4 --encoder_conf output_size=4 "
        "--decoder transducer --decoder_conf hidden_size=4 "
        "--joint_net_conf joint_space_size=4"
    )
    SLUTask.main(cmd=cmd.split())
    decode = Speech2Understand(
        slu_train_config=tmp_path / "config.yaml",
        beam_size=3,
        nbest=3,
        transducer_conf=transducer_conf,
    )
    results = decode(np.random.randn(1000))
    assert len(results) == expected
    for _, _, _, hyp in results:
        assert isinstance(hyp, TransHypothesis)


@pytest.mark.execution_timeout(50)
def test_Speech2Understand_transcript(slu_config_file):
    speech2understand = Speech2Understand(slu_train_config=slu_config_file)
    speech = np.random.randn(1000)
    transcript = torch.randint(2, 4, [1, 4], dtype=torch.long)
    results = speech2understand(speech, transcript)

    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.fixture()
def lm_config_file(tmp_path: Path, token_list):
    # Write default configuration file
    LMTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "lm"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
        ]
    )
    return tmp_path / "lm" / "config.yaml"


@pytest.mark.execution_timeout(10)
@pytest.mark.parametrize(
    "use_lm, token_type",
    [
        (False, "char"),
        (True, "char"),
        (False, "bpe"),
        (False, None),
    ],
)
def test_Speech2Understand_lm(use_lm, token_type, slu_config_file, lm_config_file):
    speech2understand = Speech2Understand(
        slu_train_config=slu_config_file,
        lm_train_config=lm_config_file if use_lm else None,
        beam_size=1,
        token_type=token_type,
    )
    speech = np.random.randn(1000)
    results = speech2understand(speech)
    for text, token, token_int, hyp in results:
        assert text is None or isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(5)
def test_Speech2Understand_quantized(slu_config_file, lm_config_file):
    speech2understand = Speech2Understand(
        slu_train_config=slu_config_file,
        lm_train_config=lm_config_file,
        beam_size=1,
        quantize_asr_model=True,
        quantize_lm=True,
    )
    speech = np.random.randn(1000)
    results = speech2understand(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.fixture()
def slu_turn_take_config_file(tmp_path: Path, token_list):
    # Write default configuration file
    SLUTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "slu"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--decoder",
            "rnn",
            "--encoder_conf",
            str({"output_size": 4}),
            "--model_conf",
            str(
                {
                    "superb_setup": True,
                    "num_class": 5,
                    "ssl_input_size": 4,
                    "use_only_last_correct": True,
                }
            ),
        ]
    )
    return tmp_path / "slu" / "config.yaml"


@pytest.mark.execution_timeout(20)
def test_Speech2Text_turn_taking(slu_turn_take_config_file):
    speech2understand = Speech2Understand(
        slu_train_config=slu_turn_take_config_file,
        beam_size=1,
        run_chunk=True,
    )
    speech = np.random.randn(5000)
    results = speech2understand(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], np.int64)
