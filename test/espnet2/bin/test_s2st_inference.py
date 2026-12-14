import string
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pytest
import sentencepiece
import torch

from espnet2.bin.s2st_inference import Speech2Speech, get_parser, main
from espnet2.tasks.s2st import S2STTask


def test_get_parser():
    assert isinstance(get_parser(), ArgumentParser)


def test_main():
    with pytest.raises(SystemExit):
        main()


@pytest.fixture()
def tgt_token_list(tmp_path: Path):
    with (tmp_path / "tgt_tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in string.ascii_letters:
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "tgt_tokens.txt"


@pytest.fixture()
def src_token_list(tmp_path: Path):
    with (tmp_path / "src_tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in string.ascii_letters:
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "src_tokens.txt"


@pytest.fixture()
def unit_token_list(tmp_path: Path):
    with (tmp_path / "unit_tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in range(10):
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "unit_tokens.txt"


@pytest.fixture()
def s2st_config_file(tmp_path: Path, tgt_token_list, src_token_list, unit_token_list):
    # Write default configuration file
    S2STTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "s2st"),
            "--tgt_token_list",
            str(tgt_token_list),
            "--src_token_list",
            str(src_token_list),
            "--unit_token_list",
            str(unit_token_list),
            "--tgt_token_type",
            "char",
            "--src_token_type",
            "char",
            "--input_size",
            "20",
        ]
    )
    return tmp_path / "s2st" / "config.yaml"


@pytest.mark.execution_timeout(5)
def test_Speech2Speech(s2st_config_file):
    speech2speech = Speech2Speech(train_config=s2st_config_file, beam_size=1)
    speech = np.random.randn(1, 10, 20)
    results = speech2speech(speech)
    assert isinstance(results, dict)
    assert "feat_gen" in results.keys()
    assert isinstance(results["feat_gen"], torch.Tensor)


@pytest.mark.execution_timeout(30)
@pytest.mark.parametrize("tokenizer_case", ["char", "bpe", "missing", "override"])
def test_Speech2Speech_unity_builds_st_subtask_search(
    tmp_path, tgt_token_list, src_token_list, unit_token_list, tokenizer_case, caplog
):
    """UniTY can synthesize units even when its training BPE model moved."""
    token_type = "char"
    bpe_args = []
    inference_args = {}
    tokens = ["a", "b"]
    expected_text = "ab"
    if tokenizer_case != "char":
        token_type = "bpe"
        expected_text = "hello world"
        model_prefix = tmp_path / "training"
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter([expected_text]),
            model_prefix=str(model_prefix),
            model_type="bpe",
            vocab_size=20,
        )
        model_path = model_prefix.with_suffix(".model")
        bpe_args = ["--tgt_bpemodel", str(model_path)]
        tokens = sentencepiece.SentencePieceProcessor(
            model_file=str(model_path)
        ).encode(expected_text, out_type=str)
        if tokenizer_case in ("missing", "override"):
            relocated_model = model_path.rename(tmp_path / "relocated.model")
            if tokenizer_case == "override":
                inference_args["st_subtask_bpemodel"] = str(relocated_model)

    S2STTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "unity"),
            "--tgt_token_list",
            str(tgt_token_list),
            "--src_token_list",
            str(src_token_list),
            "--unit_token_list",
            str(unit_token_list),
            "--tgt_token_type",
            token_type,
            "--src_token_type",
            "char",
            "--input_size",
            "20",
            "--s2st_type",
            "unity",
            "--st_decoder",
            "transformer",
            "--unit_encoder",
            "transformer",
            "--unit_encoder_conf",
            "input_layer=linear",
        ]
        + bpe_args
    )
    speech2speech = Speech2Speech(
        train_config=tmp_path / "unity" / "config.yaml",
        beam_size=1,
        st_subtask_beam_size=1,
        st_subtask_minlenratio=0.5,
        maxlenratio=0.02,
        **inference_args,
    )
    scorers = speech2speech.st_subtask_beam_search.full_scorers
    assert scorers["decoder"] is speech2speech.model.st_decoder
    assert not scorers["decoder"].training
    tokenizer = speech2speech.st_subtask_tokenizer
    if tokenizer_case == "missing":
        assert tokenizer is None
        assert "--st_subtask_bpemodel" in caplog.text
        results = speech2speech(np.zeros((1, 32, 20), dtype=np.float32))
        assert isinstance(results["feat_gen"], torch.Tensor)
        assert "st_subtask_text" not in results
    else:
        assert tokenizer.tokens2text(tokens) == expected_text
