import string
import sys
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml

from espnet2.asr.transducer.beam_search_transducer import Hypothesis as TransHypothesis
from espnet2.bin.st_inference import Speech2Text, get_parser, main
from espnet2.bin.st_inference_streaming import Speech2TextStreaming
from espnet2.bin.st_inference_streaming import get_parser as get_streaming_parser
from espnet2.legacy.nets.beam_search import Hypothesis
from espnet2.legacy.nets.pytorch_backend.transformer.subsampling import TooShortUttError
from espnet2.tasks.st import STTask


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


def test_get_streaming_parser_transducer_conf():
    args = get_streaming_parser().parse_args(
        [
            "--output_dir",
            "out",
            "--data_path_and_name_and_type",
            "wav.scp,speech,sound",
            "--st_train_config",
            "config.yaml",
            "--st_model_file",
            "model.pth",
            "--transducer_conf",
            "{search_type: tsd, max_sym_exp: 3}",
        ]
    )
    assert args.transducer_conf == {"search_type": "tsd", "max_sym_exp": 3}


def test_main():
    with pytest.raises(SystemExit):
        main()


def run_inference(monkeypatch, tmp_path, outputs, *, multidecoder=False, nbest=1):
    decoder = Mock(side_effect=outputs.values())
    decoder.st_model.use_multidecoder = multidecoder
    loader = [([key], {"speech": torch.zeros(1, 10)}) for key in outputs]
    monkeypatch.setattr(Speech2Text, "from_pretrained", Mock(return_value=decoder))
    monkeypatch.setattr(STTask, "build_streaming_iterator", Mock(return_value=loader))
    monkeypatch.setattr(STTask, "build_preprocess_fn", Mock())
    monkeypatch.setattr(STTask, "build_collate_fn", Mock())
    main(
        [
            "--output_dir",
            str(tmp_path),
            "--data_path_and_name_and_type",
            "wav.scp,speech,sound",
            "--nbest",
            str(nbest),
            "--asr_nbest",
            "2",
        ]
    )


def test_inference_two_best(monkeypatch, tmp_path):
    rows = [
        ("first", ["first"], [3], Hypothesis(yseq=[], score=0.9)),
        ("second", ["second"], [4], Hypothesis(yseq=[], score=0.5)),
    ]
    run_inference(monkeypatch, tmp_path, {"A": rows}, nbest=2)
    for rank, (text, _, _, hyp) in enumerate(rows, 1):
        output = tmp_path / f"{rank}best_recog"
        assert (output / "text").read_text() == f"A {text}\n"
        assert (output / "score").read_text() == f"A {hyp.score}\n"
    assert not (tmp_path / "1asr_best_recog").exists()


def test_inference_short_first(monkeypatch, tmp_path):
    run_inference(monkeypatch, tmp_path, {"A": TooShortUttError("short", 1, 7)})
    assert (tmp_path / "1best_recog/token").read_text() == "A <space>\n"
    assert not (tmp_path / "1asr_best_recog").exists()


def test_inference_multidecoder_short_utterances(monkeypatch, tmp_path):
    def decode(key):
        translation = (key, [key], [3], Hypothesis(yseq=[], score=1.0))
        asr = [
            (f"{key}{i}", [key], [i], Hypothesis(yseq=[], score=-i), None)
            for i in (4, 5)
        ]
        return [translation], asr

    outputs = {
        "A": decode("A"),
        "B": TooShortUttError("short", 1, 7),
        "D": TooShortUttError("short", 1, 7),
        "C": decode("C"),
    }
    run_inference(monkeypatch, tmp_path, outputs, multidecoder=True)
    assert (tmp_path / "1best_recog/text").read_text() == "A A\nB  \nD  \nC C\n"
    for rank, i in enumerate((4, 5), 1):
        output = tmp_path / f"{rank}asr_best_recog"
        assert (output / "asr_text").read_text() == f"A A{i}\nB  \nD  \nC C{i}\n"
        assert (output / "asr_token_int").read_text() == f"A {i}\nB 2\nD 2\nC {i}\n"
        assert (output / "asr_score").read_text() == f"A {-i}\nB 0.0\nD 0.0\nC {-i}\n"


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
def src_token_list(tmp_path: Path):
    with (tmp_path / "src_tokens.txt").open("w") as f:
        f.write("<blank>\n")
        for c in string.ascii_letters:
            f.write(f"{c}\n")
        f.write("<unk>\n")
        f.write("<sos/eos>\n")
    return tmp_path / "src_tokens.txt"


@pytest.fixture()
def st_config_file(tmp_path: Path, token_list, src_token_list):
    # Write default configuration file
    STTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "st"),
            "--token_list",
            str(token_list),
            "--src_token_list",
            str(src_token_list),
            "--token_type",
            "char",
        ]
    )
    return tmp_path / "st" / "config.yaml"


@pytest.mark.execution_timeout(20)
@pytest.mark.parametrize("transducer_conf, expected", [(None, 3), ({"nbest": 2}, 2)])
def test_Speech2Text_transducer_nbest(
    monkeypatch, tmp_path, token_list, src_token_list, transducer_conf, expected
):
    # The model builds its training loss, which decoding does not use
    monkeypatch.setitem(sys.modules, "warprnnt_pytorch", Mock())
    cmd = (
        f"--dry_run true --output_dir {tmp_path} --token_list {token_list} "
        f"--src_token_list {src_token_list} "
        "--token_type char --encoder_conf hidden_size=4 --encoder_conf output_size=4 "
        "--decoder transducer --decoder_conf hidden_size=4 "
        "--st_joint_net_conf joint_space_size=4"
    )
    STTask.main(cmd=cmd.split())
    decode = Speech2Text(
        st_train_config=tmp_path / "config.yaml",
        beam_size=3,
        nbest=3,
        transducer_conf=transducer_conf,
    )
    results = decode(np.random.randn(1000))
    assert len(results) == expected
    for _, _, _, hyp in results:
        assert isinstance(hyp, TransHypothesis)


@pytest.fixture()
def st_config_file_streaming(tmp_path: Path, token_list, src_token_list):
    STTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "st_streaming"),
            "--token_list",
            str(token_list),
            "--src_token_list",
            str(src_token_list),
            "--token_type",
            "char",
            "--frontend",
            "default",
            "--encoder",
            "contextual_block_transformer",
            "--encoder_conf",
            "look_ahead=16",
            "--encoder_conf",
            "hop_size=16",
            "--encoder_conf",
            "block_size=40",
            "--decoder",
            "transformer",
        ]
    )
    return tmp_path / "st_streaming" / "config.yaml"


@pytest.mark.execution_timeout(20)
def test_Speech2TextStreaming_from_pretrained(st_config_file_streaming):
    # model_tag=None skips the model-zoo download and builds from the kwargs,
    # the same path every other from_pretrained in espnet2/bin takes.
    speech2text = Speech2TextStreaming.from_pretrained(
        model_tag=None,
        st_train_config=st_config_file_streaming,
        beam_size=1,
    )
    results = speech2text(np.random.randn(2048), is_final=True)
    for text, token, token_int, hyp in results:
        assert text is None or isinstance(text, str)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(20)
def test_Speech2TextStreaming_from_pretrained_tag(
    monkeypatch, st_config_file_streaming
):
    class FakeDownloader:
        def download_and_unpack(self, model_tag):
            assert model_tag == "espnet/some_streaming_st"
            return {"st_train_config": str(st_config_file_streaming)}

    monkeypatch.setattr("espnet_model_zoo.downloader.ModelDownloader", FakeDownloader)
    speech2text = Speech2TextStreaming.from_pretrained(
        "espnet/some_streaming_st", beam_size=1
    )
    assert isinstance(speech2text, Speech2TextStreaming)
    assert speech2text.beam_search.beam_size == 1


@pytest.mark.execution_timeout(20)
@pytest.mark.parametrize(
    "nbest, transducer_nbest, incremental_decode, expected, warns",
    [
        (1, None, False, 1, False),
        (3, None, False, 1, True),
        (3, 3, False, 3, False),
        (3, 3, True, 1, True),
    ],
)
def test_Speech2TextStreaming_transducer_nbest_warning(
    monkeypatch,
    caplog,
    tmp_path,
    token_list,
    src_token_list,
    nbest,
    transducer_nbest,
    incremental_decode,
    expected,
    warns,
):
    # The model builds its training loss, which decoding does not use
    monkeypatch.setitem(sys.modules, "warprnnt_pytorch", Mock())
    cmd = (
        f"--dry_run true --output_dir {tmp_path} --token_list {token_list} "
        f"--src_token_list {src_token_list} "
        "--token_type char --encoder_conf hidden_size=4 --encoder_conf output_size=4 "
        "--decoder transducer --decoder_conf hidden_size=4 "
        "--st_joint_net_conf joint_space_size=4"
    )
    STTask.main(cmd=cmd.split())
    transducer_conf = {"search_type": "tsd"}
    if transducer_nbest is not None:
        transducer_conf["nbest"] = transducer_nbest
    caplog.clear()
    with caplog.at_level("WARNING"):
        decode = Speech2TextStreaming(
            st_train_config=tmp_path / "config.yaml",
            beam_size=3,
            nbest=nbest,
            time_sync=True,
            incremental_decode=incremental_decode,
            transducer_conf=transducer_conf,
        )
    assert (f"nbest={nbest} is given" in caplog.text) == warns
    results = decode(np.random.randn(1000), is_final=True)
    assert len(results) == expected


@pytest.mark.execution_timeout(5)
def test_Speech2Text(st_config_file):
    speech2text = Speech2Text(st_train_config=st_config_file, beam_size=1)
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


def test_Speech2Text_normalize_length(st_config_file, st_config_file_streaming):
    speech2text = Speech2Text(
        st_train_config=st_config_file, beam_size=1, normalize_length=True
    )
    assert speech2text.beam_search.normalize_length

    speech2text_streaming = Speech2TextStreaming(
        st_train_config=st_config_file_streaming, beam_size=1, normalize_length=True
    )
    assert speech2text_streaming.beam_search.normalize_length


@pytest.mark.parametrize("block_size,hop_size,look_ahead", [(40, 16, 16), (20, 8, 8)])
def test_Speech2TextStreaming_block_size(
    st_config_file_streaming, block_size, hop_size, look_ahead
):
    """The search uses the block sizes of the encoder."""
    config = yaml.safe_load(st_config_file_streaming.read_text())
    config["encoder_conf"].update(
        block_size=block_size, hop_size=hop_size, look_ahead=look_ahead
    )
    st_config_file_streaming.write_text(yaml.safe_dump(config))
    beam_search = Speech2TextStreaming(
        st_train_config=st_config_file_streaming, beam_size=1
    ).beam_search
    assert beam_search.block_size == block_size
    assert beam_search.hop_size == hop_size
    assert beam_search.look_ahead == look_ahead


@pytest.mark.execution_timeout(20)
def test_Speech2TextStreaming_recompute(st_config_file_streaming):
    """Without a blockwise encoder, the search sees each input frame once.

    Every call passes the whole input so far, as simuleval_agent.py does with
    --recompute true.
    """
    config = yaml.safe_load(st_config_file_streaming.read_text())
    config["encoder"] = "transformer"
    config["encoder_conf"] = {}
    st_config_file_streaming.write_text(yaml.safe_dump(config))
    speech2text = Speech2TextStreaming(
        st_train_config=st_config_file_streaming, beam_size=1, maxlenratio=0.1
    )
    speech = torch.randn(16000, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        enc, _ = speech2text.st_model.encode(speech[None], torch.tensor([16000]))
    frames = []
    forward = speech2text.beam_search.forward

    def record(*args, **kwargs):
        nbest = forward(*args, **kwargs)
        frames.append(len(speech2text.beam_search.encbuffer))
        return nbest

    speech2text.beam_search.forward = record
    for end in (8000, 12000, 16000):
        results = speech2text(speech[:end], is_final=end == 16000)
    assert frames[-1] == enc.size(1)
    assert len(results[0][3].yseq) - 2 <= max(1, int(0.1 * enc.size(1)))


@pytest.mark.parametrize("speech_length", [16000, 16050])
@pytest.mark.parametrize("chunk", [128, 205, 410, 640, 1000, 1600])
@pytest.mark.parametrize(
    "n_fft,win_length,hop_length", [(512, 512, 128), (512, 400, 160), (256, 256, 128)]
)
def test_Speech2TextStreaming_frontend(
    st_config_file_streaming, chunk, n_fft, win_length, hop_length, speech_length
):
    config = yaml.safe_load(st_config_file_streaming.read_text())
    config["frontend_conf"] = dict(
        n_fft=n_fft, win_length=win_length, hop_length=hop_length
    )
    config["normalize"] = None
    st_config_file_streaming.write_text(yaml.safe_dump(config))
    speech2text = Speech2TextStreaming(
        st_train_config=st_config_file_streaming, beam_size=1
    )
    speech = torch.randn(speech_length, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        offline, _ = speech2text.st_model._extract_feats(
            speech[None], torch.tensor([speech.numel()])
        )
        feats, states = [], None
        for start in range(0, speech.numel(), chunk):
            feat, _, states = speech2text.apply_frontend(
                speech[start : start + chunk],
                states,
                is_final=start + chunk >= speech.numel(),
            )
            if feat is not None:
                feats.append(feat)
    streamed = torch.cat(feats, dim=1)
    assert streamed.shape == offline.shape
    torch.testing.assert_close(streamed, offline, rtol=0, atol=1e-5)


@pytest.mark.execution_timeout(20)
@pytest.mark.parametrize("chunk", [1, 32, 128, 512])
def test_Speech2TextStreaming_chunked(st_config_file_streaming, chunk):
    speech2text = Speech2TextStreaming(
        st_train_config=st_config_file_streaming, beam_size=1
    )
    speech = np.random.default_rng(0).standard_normal(10000)
    for start in range(0, len(speech), chunk):
        results = speech2text(
            speech[start : start + chunk], is_final=start + chunk >= len(speech)
        )
    assert results
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)
