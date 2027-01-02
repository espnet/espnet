import logging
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
from espnet2.bin import asr_inference_streaming
from espnet2.bin.asr_inference import Speech2Text, get_parser, main
from espnet2.bin.asr_inference_streaming import Speech2TextStreaming
from espnet2.bin.whisper_export_vocabulary import export_vocabulary
from espnet2.legacy.nets.beam_search import Hypothesis
from espnet2.legacy.nets.beam_search_timesync import BeamSearchTimeSync
from espnet2.tasks.asr import ASRTask
from espnet2.tasks.enh_s2t import EnhS2TTask
from espnet2.tasks.lm import LMTask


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


def test_get_parser_hugging_face_decoder_conf():
    base = [
        "--output_dir",
        "out",
        "--data_path_and_name_and_type",
        "wav.scp,speech,sound",
    ]
    args = get_parser().parse_args(base)
    assert args.hugging_face_decoder_conf == {}

    args = get_parser().parse_args(
        base
        + ["--hugging_face_decoder_conf", "num_beams=4"]
        + ["--hugging_face_decoder_conf", "max_new_tokens=32"]
    )
    assert args.hugging_face_decoder_conf == {"num_beams": 4, "max_new_tokens": 32}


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
def asr_config_file(tmp_path: Path, token_list):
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


@pytest.mark.execution_timeout(5)
def test_Speech2Text(asr_config_file, lm_config_file):
    speech2text = Speech2Text(
        asr_train_config=asr_config_file, lm_train_config=lm_config_file, beam_size=1
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(20)
@pytest.mark.parametrize("transducer_conf, expected", [(None, 3), ({"nbest": 2}, 2)])
def test_Speech2Text_transducer_nbest(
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
    ASRTask.main(cmd=cmd.split())
    decode = Speech2Text(
        asr_train_config=tmp_path / "config.yaml",
        beam_size=3,
        nbest=3,
        transducer_conf=transducer_conf,
    )
    results = decode(np.random.randn(1000))
    assert len(results) == expected
    for _, _, _, hyp in results:
        assert isinstance(hyp, TransHypothesis)


@pytest.mark.execution_timeout(10)
def test_Speech2Text_quantized(asr_config_file, lm_config_file):
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        lm_train_config=lm_config_file,
        beam_size=1,
        quantize_asr_model=True,
        quantize_lm=True,
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(10)
def test_Speech2Text_time_sync(asr_config_file, lm_config_file):
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        lm_train_config=lm_config_file,
        beam_size=2,
        ctc_weight=0.5,
        time_sync=True,
    )
    assert isinstance(speech2text.beam_search, BeamSearchTimeSync)
    speech = np.random.randn(1000)
    results = speech2text(speech)
    assert len(results) > 0
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(30)
def test_Speech2Text_s4_decoder(asr_config_file):
    config = yaml.safe_load(asr_config_file.read_text())
    config["encoder_conf"] = {"output_size": 16, "hidden_size": 16, "num_layers": 1}
    config["decoder"] = "s4"
    config["decoder_conf"] = {
        "n_layers": 1,
        "layer": [{"_name_": "s4", "keops": True}, {"_name_": "mha", "n_head": 4}],
        "residual": "residual",
        "norm": "layer",
    }
    asr_config_file.write_text(yaml.safe_dump(config))
    speech2text = Speech2Text(asr_train_config=asr_config_file, beam_size=2)
    results = speech2text(np.random.randn(1000))
    assert results
    assert isinstance(results[0][-1], Hypothesis)


@pytest.fixture()
def asr_config_file_transformer(tmp_path: Path, token_list):
    # A decoder whose scorers are batch scorers, as required by batch decoding
    ASRTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "asr_transformer"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--decoder",
            "transformer",
        ]
    )
    return tmp_path / "asr_transformer" / "config.yaml"


@pytest.mark.execution_timeout(60)
@pytest.mark.parametrize("ctc_weight", [0.0, 0.3])
def test_Speech2Text_batch_decode(
    asr_config_file_transformer, lm_config_file, ctc_weight
):
    """`batch_decode` must reproduce the per-utterance results."""
    kwargs = dict(
        asr_train_config=asr_config_file_transformer,
        lm_train_config=lm_config_file,
        beam_size=2,
        ctc_weight=ctc_weight,
        lm_weight=0.3,
    )
    single = Speech2Text(batch_size=1, **kwargs)
    batched = Speech2Text(batch_size=3, **kwargs)
    # both are randomly initialized, so make them the same model
    batched.asr_model.load_state_dict(single.asr_model.state_dict())
    batched.beam_search.nn_dict.load_state_dict(single.beam_search.nn_dict.state_dict())

    lengths = [16000, 12000, 20000]
    speeches = [np.random.randn(n) for n in lengths]

    # the encoder sees one utterance at a time in both cases, so that the
    # comparison isolates the beam search from feature-extraction padding
    expected = [single(s) for s in speeches]
    encs = []
    for n, sp in zip(lengths, speeches):
        enc, enc_olens = batched.asr_model.encode(
            speech=torch.tensor(sp).float().unsqueeze(0),
            speech_lengths=torch.tensor([n]),
        )
        encs.append(enc[0, : enc_olens[0]])

    padded = torch.zeros(len(encs), max(e.size(0) for e in encs), encs[0].size(1))
    for i, e in enumerate(encs):
        padded[i, : e.size(0)] = e
    enc_lengths = torch.tensor([e.size(0) for e in encs])
    nbest_hyps = batched.beam_search(
        x=padded,
        x_lengths=enc_lengths,
        maxlenratio=batched.maxlenratio,
        minlenratio=batched.minlenratio,
    )
    actual = [batched._hyps_to_results(hyps) for hyps in nbest_hyps]

    assert len(actual) == len(speeches)
    for exp, act in zip(expected, actual):
        assert [e[1] for e in exp] == [a[1] for a in act]
        np.testing.assert_allclose(
            float(exp[0][3].score), float(act[0][3].score), rtol=1e-4
        )


@pytest.mark.execution_timeout(60)
def test_Speech2Text_batch_decode_end_to_end(asr_config_file_transformer):
    """`batch_decode` accepts a collated batch and restores the input order."""
    batched = Speech2Text(
        asr_train_config=asr_config_file_transformer, beam_size=2, batch_size=3
    )
    lengths = [16000, 12000, 20000]
    padded = torch.zeros(len(lengths), max(lengths))
    for i, n in enumerate(lengths):
        padded[i, :n] = torch.randn(n)

    results = batched.batch_decode(padded, torch.tensor(lengths))
    assert len(results) == len(lengths)
    for res in results:
        text, token, token_int, hyp = res[0]
        assert isinstance(text, str)
        assert isinstance(hyp, Hypothesis)

    # decoding the same utterances in a different order gives the same results
    perm = [2, 0, 1]
    shuffled = batched.batch_decode(
        padded[perm], torch.tensor([lengths[i] for i in perm])
    )
    for j, i in enumerate(perm):
        assert [r[1] for r in shuffled[j]] == [r[1] for r in results[i]]
        # compare scores too, so that a wrong permutation is still caught when
        # two utterances happen to decode to the same tokens
        np.testing.assert_allclose(
            [float(r[3].score) for r in shuffled[j]],
            [float(r[3].score) for r in results[i]],
            rtol=1e-5,
        )


def test_Speech2Text_batch_decode_rejects_non_batch_scorer(
    asr_config_file, lm_config_file
):
    """The RNN decoder is not a batch scorer, so batching must be refused."""
    with pytest.raises(NotImplementedError):
        Speech2Text(
            asr_train_config=asr_config_file,
            lm_train_config=lm_config_file,
            beam_size=1,
            batch_size=2,
        )


@pytest.mark.execution_timeout(60)
def test_Speech2Text_batch_decode_rtf_log_contract(asr_config_file_transformer, caplog):
    """Keep the log lines `calculate_rtf.py` parses one-per-utterance.

    `pyscripts/utils/calculate_rtf.py` reads a decoding start time from every
    `INFO: speech length: <int>` line and an end time from every
    `INFO: ... best hypo` line, and asserts the two counts match. Logging one
    line for the whole batch, or pluralizing the wording, breaks the recipe at
    stage 12 without breaking any decoding result.
    """
    batched = Speech2Text(
        asr_train_config=asr_config_file_transformer, beam_size=2, batch_size=3
    )
    lengths = [16000, 12000, 20000]
    padded = torch.zeros(len(lengths), max(lengths))
    for i, n in enumerate(lengths):
        padded[i, :n] = torch.randn(n)

    with caplog.at_level(logging.INFO):
        batched.batch_decode(padded, torch.tensor(lengths))

    # calculate_rtf.py matches "INFO: " immediately followed by the marker,
    # against the formatted line, so reproduce that exactly. A prefix inserted
    # between the level and the marker is enough to break it.
    lines = [f"{r.levelname}: {r.getMessage()}" for r in caplog.records]
    starts = [ln for ln in lines if "INFO: speech length" in ln]
    ends = [ln for ln in lines if "INFO: best hypo" in ln]
    assert len(starts) == len(lengths), starts
    assert len(ends) == len(lengths), [ln for ln in lines if "best hypo" in ln]
    # each start line must parse the way calculate_rtf.py parses it
    for line in starts:
        int(line.split("speech length: ")[1])


@pytest.mark.parametrize("lengths", [(3,), (9, 3), (8, 4, 5)])
def test_streaming_simulated_chunks(tmp_path, monkeypatch, lengths):
    task = Mock()
    decoder = Mock(return_value=[])
    monkeypatch.setattr(asr_inference_streaming, "ASRTask", task)
    monkeypatch.setattr(
        asr_inference_streaming, "Speech2TextStreaming", Mock(return_value=decoder)
    )
    task.build_streaming_iterator.return_value = [
        ([str(i)], {"speech": torch.arange(n).unsqueeze(0)})
        for i, n in enumerate(lengths)
    ]
    asr_inference_streaming.main(
        [
            "--output_dir",
            str(tmp_path),
            "--asr_train_config",
            "config.yaml",
            "--asr_model_file",
            "model.pth",
            "--data_path_and_name_and_type",
            "wav.scp,speech,sound",
            "--sim_chunk_length",
            "4",
        ]
    )

    chunks = []
    utterances = []
    for call in decoder.call_args_list:
        chunks.append(call.args[0] if call.args else call.kwargs["speech"])
        if call.kwargs["is_final"]:
            utterances.append(torch.cat(chunks))
            chunks = []
    assert not chunks
    assert len(utterances) == len(lengths)
    for speech, length in zip(utterances, lengths):
        torch.testing.assert_close(speech, torch.arange(length))


@pytest.fixture()
def asr_config_file_streaming(tmp_path: Path, token_list):
    # Write default configuration file
    ASRTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "asr_streaming"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--decoder",
            "transformer",
            "--encoder",
            "contextual_block_transformer",
        ]
    )
    return tmp_path / "asr_streaming" / "config.yaml"


@pytest.mark.parametrize("speech_length", [16000, 16050])
@pytest.mark.parametrize("chunk", [128, 205, 410, 640, 1000, 1600])
@pytest.mark.parametrize(
    "n_fft,win_length,hop_length", [(512, 512, 128), (512, 400, 160), (256, 256, 128)]
)
def test_Speech2Text_streaming_frontend(
    asr_config_file_streaming, chunk, n_fft, win_length, hop_length, speech_length
):
    config = yaml.safe_load(asr_config_file_streaming.read_text())
    config["frontend"] = "default"
    config["encoder_conf"] = dict(look_ahead=16, hop_size=16, block_size=40)
    config["frontend_conf"] = dict(
        n_fft=n_fft, win_length=win_length, hop_length=hop_length
    )
    config["normalize"] = None
    asr_config_file_streaming.write_text(yaml.safe_dump(config))
    speech2text = Speech2TextStreaming(
        asr_train_config=asr_config_file_streaming, beam_size=1
    )
    speech = torch.randn(speech_length, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        offline, _ = speech2text.asr_model._extract_feats(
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
def test_Speech2Text_streaming_from_pretrained(asr_config_file_streaming):
    with open(asr_config_file_streaming, "r", encoding="utf-8") as f:
        asr_train_config = yaml.full_load(f.read())
    asr_train_config["frontend"] = "default"
    asr_train_config["encoder_conf"] = {
        "look_ahead": 16,
        "hop_size": 16,
        "block_size": 40,
    }
    with open(asr_config_file_streaming, "w", encoding="utf-8") as f:
        yaml.dump(asr_train_config, f)
    # model_tag=None skips the model-zoo download and builds from the kwargs,
    # the same path every other from_pretrained in espnet2/bin takes.
    speech2text = Speech2TextStreaming.from_pretrained(
        model_tag=None,
        asr_train_config=asr_config_file_streaming,
        beam_size=1,
    )
    results = speech2text(np.random.randn(2048), is_final=True)
    for text, token, token_int, hyp in results:
        assert text is None or isinstance(text, str)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(20)
def test_Speech2Text_streaming_from_pretrained_tag(
    monkeypatch, asr_config_file_streaming
):
    with open(asr_config_file_streaming, "r", encoding="utf-8") as f:
        asr_train_config = yaml.full_load(f.read())
    asr_train_config["frontend"] = "default"
    asr_train_config["encoder_conf"] = {
        "look_ahead": 16,
        "hop_size": 16,
        "block_size": 40,
    }
    with open(asr_config_file_streaming, "w", encoding="utf-8") as f:
        yaml.dump(asr_train_config, f)

    # A tag goes through espnet_model_zoo, whose unpacked files become the
    # constructor's keyword arguments; the downloader itself is faked so the
    # test stays offline.
    class FakeDownloader:
        def download_and_unpack(self, model_tag):
            assert model_tag == "espnet/some_streaming_asr"
            return {"asr_train_config": str(asr_config_file_streaming)}

    monkeypatch.setattr("espnet_model_zoo.downloader.ModelDownloader", FakeDownloader)
    speech2text = Speech2TextStreaming.from_pretrained(
        "espnet/some_streaming_asr", beam_size=1
    )
    assert isinstance(speech2text, Speech2TextStreaming)
    assert speech2text.beam_search.beam_size == 1


@pytest.mark.execution_timeout(20)
def test_Speech2Text_streaming_over_a_built_model(asr_config_file_streaming):
    """asr_model + asr_train_args in place of the files: the same decoder."""
    with open(asr_config_file_streaming, "r", encoding="utf-8") as f:
        asr_train_config = yaml.full_load(f.read())
    asr_train_config["frontend"] = "default"
    asr_train_config["encoder_conf"] = {
        "look_ahead": 16,
        "hop_size": 16,
        "block_size": 40,
    }
    with open(asr_config_file_streaming, "w", encoding="utf-8") as f:
        yaml.dump(asr_train_config, f)
    from_files = Speech2TextStreaming(
        asr_train_config=asr_config_file_streaming, beam_size=1
    )
    over_model = Speech2TextStreaming(
        asr_model=from_files.asr_model,
        asr_train_args=from_files.asr_train_args,
        beam_size=1,
    )
    assert over_model.asr_model is from_files.asr_model
    speech = np.random.randn(6000)
    expected = from_files(speech, is_final=True)
    actual = over_model(speech, is_final=True)
    assert [r[2] for r in actual] == [r[2] for r in expected]
    with pytest.raises(ValueError, match="asr_train_config, or asr_model"):
        Speech2TextStreaming(beam_size=1)
    with pytest.raises(ValueError, match="needs its asr_train_args"):
        Speech2TextStreaming(asr_model=from_files.asr_model)


@pytest.mark.execution_timeout(20)
def test_Speech2Text_streaming(asr_config_file_streaming, lm_config_file):
    file = open(asr_config_file_streaming, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["frontend"] = "default"
    asr_train_config["encoder_conf"] = {
        "look_ahead": 16,
        "hop_size": 16,
        "block_size": 40,
    }
    # Change the configuration file
    with open(asr_config_file_streaming, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2TextStreaming(
        asr_train_config=asr_config_file_streaming,
        lm_train_config=lm_config_file,
        beam_size=1,
    )
    speech = np.random.randn(10000)
    for sim_chunk_length in [1, 32, 128, 512, 1024, 2048]:
        if (len(speech) // sim_chunk_length) > 1:
            for i in range(len(speech) // sim_chunk_length):
                speech2text(
                    speech=speech[i * sim_chunk_length : (i + 1) * sim_chunk_length],
                    is_final=False,
                )
            results = speech2text(
                speech[(i + 1) * sim_chunk_length : len(speech)], is_final=True
            )
        else:
            results = speech2text(speech)
        for text, token, token_int, hyp in results:
            assert isinstance(text, str)
            assert isinstance(token[0], str)
            assert isinstance(token_int[0], int)
            assert isinstance(hyp, Hypothesis)

    # Test edge case: https://github.com/espnet/espnet/pull/4216
    file = open(asr_config_file_streaming, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["frontend"] = "default"
    asr_train_config["frontend_conf"] = {
        "n_fft": 256,
        "win_length": 256,
        "hop_length": 128,
    }
    # Change the configuration file
    with open(asr_config_file_streaming, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2TextStreaming(
        asr_train_config=asr_config_file_streaming,
        lm_train_config=lm_config_file,
        beam_size=1,
    )
    # edge case: speech is exactly multiple of sim_chunk_length, e.g., 10240 = 5 x 2048
    speech = np.random.randn(10240)
    for sim_chunk_length in [1, 32, 64, 128, 512, 1024, 2048]:
        if (len(speech) // sim_chunk_length) > 1:
            for i in range(len(speech) // sim_chunk_length):
                speech2text(
                    speech=speech[i * sim_chunk_length : (i + 1) * sim_chunk_length],
                    is_final=False,
                )
            results = speech2text(
                speech[(i + 1) * sim_chunk_length : len(speech)], is_final=True
            )
        else:
            results = speech2text(speech)
        for text, token, token_int, hyp in results:
            assert isinstance(text, str)
            assert isinstance(token[0], str)
            assert isinstance(token_int[0], int)
            assert isinstance(hyp, Hypothesis)


@pytest.fixture()
def enh_asr_config_file(tmp_path: Path, token_list):
    # Write default configuration file
    EnhS2TTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "enh_asr"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--asr_decoder",
            "rnn",
        ]
    )
    return tmp_path / "enh_asr" / "config.yaml"


@pytest.mark.execution_timeout(5)
def test_EnhS2T_Speech2Text(enh_asr_config_file, lm_config_file):
    speech2text = Speech2Text(
        asr_train_config=enh_asr_config_file,
        lm_train_config=lm_config_file,
        beam_size=1,
        enh_s2t_task=True,
    )
    speech = np.random.randn(10240)
    results = speech2text(speech)
    for ret in results:
        for text, token, token_int, hyp in ret:
            assert isinstance(text, str)
            assert isinstance(token[0], str)
            assert isinstance(token_int[0], int)
            assert isinstance(hyp, Hypothesis)


@pytest.fixture()
def token_list_hugging_face(tmp_path: Path, request):
    max_tokens = request.param if hasattr(request, "param") else 250023
    with (tmp_path / "tokens_hugging_face.txt").open("w") as f:
        f.write("<s>\n")
        f.write("<pad>\n")
        f.write("</s>\n")
        f.write("<unk>\n")
        for c in range(max_tokens):
            f.write(f"{c}\n")
    return tmp_path / "tokens_hugging_face.txt"


@pytest.fixture()
def token_list_whisper(tmp_path: Path):
    pytest.importorskip("whisper")
    tknlist_path = tmp_path / "token_whisper.txt"
    tknlist_path.touch()

    export_vocabulary(
        output=str(tknlist_path),
        whisper_model="whisper_multilingual",
        whisper_language="en",
        log_level="INFO",
    )
    return tmp_path / "token_whisper.txt"


@pytest.fixture()
def token_list_whisper_lang_add(tmp_path: Path):
    add_tknlist_path = tmp_path / "add_token_list.txt"
    with open(add_tknlist_path, "w") as f:
        f.write("<|er|>\n")
    return tmp_path / "add_token_list.txt"


@pytest.fixture()
def token_list_whisper_lang(tmp_path: Path, token_list_whisper_lang_add):
    pytest.importorskip("whisper")
    tknlist_path = tmp_path / "token_whisper_lang.txt"
    tknlist_path.touch()

    export_vocabulary(
        output=str(tknlist_path),
        whisper_model="whisper_multilingual",
        whisper_language="en",
        log_level="INFO",
        add_token_file_name=str(token_list_whisper_lang_add),
    )
    return tmp_path / "token_whisper_lang.txt"


@pytest.mark.parametrize(
    "model_name_or_path",
    [
        "hf-internal-testing/tiny-random-MBartModel",
    ],
)
@pytest.mark.parametrize("token_list_hugging_face", [250023], indirect=True)
@pytest.mark.execution_timeout(30)
def test_Speech2Text_hugging_face(
    asr_config_file, token_list_hugging_face, model_name_or_path
):
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["token_type"] = "hugging_face"
    asr_train_config["bpemodel"] = "facebook/mbart-large-50-many-to-many-mmt"
    asr_train_config["token_list"] = str(token_list_hugging_face)
    asr_train_config["model_conf"]["ignore_id"] = 1
    asr_train_config["model_conf"]["sym_blank"] = "<pad>"
    asr_train_config["model_conf"]["sym_sos"] = "<s>"
    asr_train_config["model_conf"]["sym_eos"] = "</s>"
    asr_train_config["decoder"] = "hugging_face_transformers"
    asr_train_config["decoder_conf"] = {
        "model_name_or_path": model_name_or_path,
    }
    # Change the configuration file
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        hugging_face_decoder=True,
        hugging_face_decoder_conf={"num_beams": 2, "max_new_tokens": 4},
        ctc_weight=0.0,
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.parametrize(
    "model_name_or_path",
    [
        # test a model with tokenizer.padding_side=="left"
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
        # test a model with tokenizer.padding_side=="right"
        "hf-internal-testing/tiny-random-BloomForCausalLM",
    ],
)
@pytest.mark.parametrize("prefix", ["prefix", ""])
@pytest.mark.parametrize("postfix", ["postfix", ""])
@pytest.mark.parametrize("token_list_hugging_face", [1020], indirect=True)
@pytest.mark.execution_timeout(60)
def test_Speech2Text_hugging_face_causal_lm(
    asr_config_file, token_list_hugging_face, model_name_or_path, prefix, postfix
):
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["token_type"] = "hugging_face"
    asr_train_config["bpemodel"] = model_name_or_path
    asr_train_config["token_list"] = str(token_list_hugging_face)
    asr_train_config["model_conf"]["ignore_id"] = 1
    asr_train_config["model_conf"]["sym_blank"] = "<pad>"
    asr_train_config["model_conf"]["sym_sos"] = "<s>"
    asr_train_config["model_conf"]["sym_eos"] = "</s>"
    asr_train_config["decoder"] = "hugging_face_transformers"
    asr_train_config["decoder_conf"] = {
        "model_name_or_path": model_name_or_path,
        "causal_lm": True,
        "prefix": prefix,
        "postfix": postfix,
    }
    # Change the configuration file
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        hugging_face_decoder=True,
        hugging_face_decoder_conf={"num_beams": 2, "max_new_tokens": 4},
        ctc_weight=0.0,
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.fixture()
def asr_config_file_pit(tmp_path: Path, token_list):
    # Write default configuration file
    ASRTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "asr_pit"),
            "--token_list",
            str(token_list),
            "--token_type",
            "char",
            "--decoder",
            "transformer",
            "--encoder",
            "transformer_multispkr",
        ]
    )
    return tmp_path / "asr_pit" / "config.yaml"


@pytest.mark.execution_timeout(20)
def test_Speech2Text_pit(asr_config_file_pit, lm_config_file):
    file = open(asr_config_file_pit, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["frontend"] = "default"
    asr_train_config["encoder_conf"] = {"num_inf": 2}
    asr_train_config["ctc_conf"] = {"reduce": False}
    asr_train_config["model"] = "pit_espnet"
    asr_train_config["model_conf"] = {"num_inf": 2, "num_ref": 2}
    # Change the configuration file
    with open(asr_config_file_pit, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file_pit,
        lm_train_config=lm_config_file,
        beam_size=1,
        multi_asr=True,
    )
    speech = np.random.randn(10000)
    results = speech2text(speech)
    for ret in results:
        for text, token, token_int, hyp in ret:
            assert isinstance(text, str)
            assert isinstance(token[0], str)
            assert isinstance(token_int[0], int)
            assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(20)
@pytest.mark.parametrize(
    "encoder_class", ["transformer", "conformer", "e_branchformer"]
)
def test_Speech2Text_interctc(asr_config_file, lm_config_file, encoder_class):
    # Change the configuration file to enable InterCTC
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["encoder"] = encoder_class
    asr_train_config["encoder_conf"]["interctc_layer_idx"] = [1, 2]
    asr_train_config["model_conf"]["interctc_weight"] = 0.5
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)

    speech2text = Speech2Text(
        asr_train_config=asr_config_file, lm_train_config=lm_config_file, beam_size=1
    )
    speech = np.random.randn(1000)
    results, interctc_res = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)

    assert isinstance(interctc_res, dict)
    for k, tokens in interctc_res.items():
        assert isinstance(k, int)
        assert isinstance(tokens, list)
        assert isinstance(tokens[0], str)


@pytest.mark.execution_timeout(10)
def test_Speech2Text_whisper(
    asr_config_file,
    token_list_whisper,
):
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["token_type"] = "whisper"
    asr_train_config["bpemodel"] = "whisper_multilingual"
    asr_train_config["token_list"] = str(token_list_whisper)
    asr_train_config["model_conf"]["ignore_id"] = 1
    asr_train_config["model_conf"]["sym_blank"] = "<pad>"
    asr_train_config["model_conf"]["sym_sos"] = "<s>"
    asr_train_config["model_conf"]["sym_eos"] = "</s>"
    # Change the configuration file
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        ctc_weight=0.0,
        maxlenratio=-1,
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(50)
def test_Speech2Text_whisper_prompt(
    asr_config_file, token_list_whisper_lang, token_list_whisper_lang_add
):
    pytest.importorskip("whisper")
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["token_type"] = "whisper"
    asr_train_config["bpemodel"] = "whisper_multilingual"
    asr_train_config["token_list"] = str(token_list_whisper_lang)
    asr_train_config["model_conf"]["ignore_id"] = 1
    asr_train_config["model_conf"]["sym_blank"] = "<pad>"
    asr_train_config["model_conf"]["sym_sos"] = "<s>"
    asr_train_config["model_conf"]["sym_eos"] = "</s>"
    # Change the configuration file
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        ctc_weight=0.0,
        maxlenratio=-1,
        lang_prompt_token="<|en|> <|er|>",
        prompt_token_file=str(token_list_whisper_lang_add),
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(50)
def test_Speech2Text_whisper_nlp_prompt(
    asr_config_file,
    token_list_whisper,
):
    pytest.importorskip("whisper")
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["token_type"] = "whisper"
    asr_train_config["bpemodel"] = "whisper_multilingual"
    asr_train_config["token_list"] = str(token_list_whisper)
    asr_train_config["model_conf"]["ignore_id"] = 1
    asr_train_config["model_conf"]["sym_blank"] = "<pad>"
    asr_train_config["model_conf"]["sym_sos"] = "<s>"
    asr_train_config["model_conf"]["sym_eos"] = "</s>"
    # Change the configuration file
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        ctc_weight=0.0,
        maxlenratio=-1,
        nlp_prompt_token="Emotion Recognition",
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


@pytest.mark.execution_timeout(50)
def test_Speech2Text_whisper_lid_prompt(
    asr_config_file,
    token_list_whisper,
):
    pytest.importorskip("whisper")
    file = open(asr_config_file, "r", encoding="utf-8")
    asr_train_config = file.read()
    asr_train_config = yaml.full_load(asr_train_config)
    asr_train_config["token_type"] = "whisper"
    asr_train_config["bpemodel"] = "whisper_multilingual"
    asr_train_config["token_list"] = str(token_list_whisper)
    asr_train_config["model_conf"]["ignore_id"] = 1
    asr_train_config["model_conf"]["sym_blank"] = "<pad>"
    asr_train_config["model_conf"]["sym_sos"] = "<s>"
    asr_train_config["model_conf"]["sym_eos"] = "</s>"
    # Change the configuration file
    with open(asr_config_file, "w", encoding="utf-8") as files:
        yaml.dump(asr_train_config, files)
    speech2text = Speech2Text(
        asr_train_config=asr_config_file,
        ctc_weight=0.0,
        maxlenratio=-1,
        lid_prompt=True,
    )
    speech = np.random.randn(1000)
    results = speech2text(speech)
    for text, token, token_int, hyp in results:
        assert isinstance(text, str)
        assert isinstance(token[0], str)
        assert isinstance(token_int[0], int)
        assert isinstance(hyp, Hypothesis)


def test_Speech2Text_decodes_a_list_of_utterances_as_a_batch(
    asr_config_file_transformer,
):
    """A list input is one batched beam search, one n-best list per utterance.

    Equal lengths keep the encoder free of padding, so the batched results
    must equal the single-utterance ones exactly.
    """
    from espnet2.bin.asr_inference import Speech2Text

    speech2text = Speech2Text(
        asr_train_config=asr_config_file_transformer, beam_size=2, nbest=2
    )
    rng = np.random.RandomState(0)
    speech = [rng.randn(32000).astype(np.float32) for _ in range(3)]

    single = [speech2text(s) for s in speech]
    batched = speech2text(speech)

    assert len(batched) == 3
    for one, many in zip(single, batched):
        assert [(r[0], r[2]) for r in one] == [(r[0], r[2]) for r in many]
    # a padded tensor plus lengths is still accepted
    padded = torch.zeros(3, 40000)
    for i, s in enumerate(speech):
        padded[i, : len(s)] = torch.from_numpy(s)
    again = speech2text.batch_decode(padded, torch.tensor([32000] * 3))
    assert [r[0][0] for r in again] == [r[0][0] for r in batched]


def test_Speech2Text_batch_decode_splits_a_batch_that_does_not_fit(
    asr_config_file_transformer, monkeypatch, caplog
):
    """An out-of-memory batch is retried in halves, not failed."""
    import logging

    from espnet2.bin.asr_inference import Speech2Text

    speech2text = Speech2Text(asr_train_config=asr_config_file_transformer, beam_size=1)
    encode = speech2text.asr_model.encode
    seen = []

    def encode_up_to_two(speech, speech_lengths, **kwargs):
        seen.append(speech.size(0))
        if speech.size(0) > 2:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return encode(speech, speech_lengths, **kwargs)

    monkeypatch.setattr(speech2text.asr_model, "encode", encode_up_to_two)
    rng = np.random.RandomState(0)
    speech = [
        rng.randn(n).astype(np.float32) for n in (16000, 24000, 8000, 20000, 12000)
    ]
    with caplog.at_level(logging.WARNING):
        results = speech2text(speech)

    assert len(results) == 5
    # 5 fails -> 3 + 2; 3 fails -> 2 + 1; every batch of at most two succeeds
    assert seen == [5, 3, 2, 1, 2], seen
    warned = [
        r.getMessage() for r in caplog.records if "Out of memory" in r.getMessage()
    ]
    assert warned and "24000" in warned[0] and "batch size" in warned[0].lower()


@pytest.mark.parametrize("config", ["asr_config_file_transformer", "asr_config_file"])
def test_Speech2Text_reports_an_utterance_that_does_not_fit(
    config, request, monkeypatch
):
    """The message names the utterance, on the batched and the fallback path."""
    from espnet2.bin.asr_inference import Speech2Text

    speech2text = Speech2Text(
        asr_train_config=request.getfixturevalue(config), beam_size=1
    )

    def never(speech, speech_lengths, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(speech2text.asr_model, "encode", never)
    with pytest.raises(RuntimeError, match="single utterance of 48000 samples"):
        speech2text([np.zeros(48000, dtype=np.float32)])
    # anything that is not an OOM is left alone
    monkeypatch.setattr(
        speech2text.asr_model,
        "encode",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("not memory")),
    )
    with pytest.raises(ValueError, match="not memory"):
        speech2text([np.zeros(16000, dtype=np.float32)] * 2)


def test_Speech2Text_list_input_falls_back_without_batch_beam_search(
    asr_config_file, caplog
):
    """A search that cannot batch still serves a list, one utterance at a time.

    The default test config has an RNN decoder, which is not a batch scorer,
    so `Speech2Text` falls back to the plain `BeamSearch` on its own.
    """
    import logging

    from espnet2.bin.asr_inference import Speech2Text
    from espnet2.legacy.nets.batch_beam_search import BatchBeamSearch

    speech2text = Speech2Text(asr_train_config=asr_config_file, beam_size=1)
    assert type(speech2text.beam_search) is not BatchBeamSearch
    rng = np.random.RandomState(0)
    speech = [rng.randn(16000).astype(np.float32) for _ in range(2)]
    with caplog.at_level(logging.WARNING):
        results = speech2text(speech)
        speech2text(speech)
    assert len(results) == 2
    assert [r[0][0] for r in results] == [speech2text(s)[0][0] for s in speech]
    notes = [r for r in caplog.records if "one at a time" in r.getMessage()]
    assert len(notes) == 1, "warned once, not per call"


def test_Speech2Text_batch_decode_accepts_numpy_and_lists(asr_config_file_transformer):
    """A padded numpy array or a list of utterances decodes like the tensor."""
    batched = Speech2Text(
        asr_train_config=asr_config_file_transformer, beam_size=2, batch_size=3
    )
    lengths = [16000, 12000, 20000]
    padded = torch.zeros(len(lengths), max(lengths))
    for i, n in enumerate(lengths):
        padded[i, :n] = torch.randn(n)
    expected = batched.batch_decode(padded, torch.tensor(lengths))

    from_numpy = batched.batch_decode(padded.numpy(), np.array(lengths))
    from_list = batched.batch_decode(
        [padded[i, :n].numpy() for i, n in enumerate(lengths)]
    )
    from_vectors = batched.batch_decode(
        [padded[0, : lengths[0], None], padded[1, None, : lengths[1]], padded[2]]
    )
    with_int_lengths = batched.batch_decode(padded, lengths)
    with_numpy_ints = batched.batch_decode(padded, [np.int64(x) for x in lengths])
    for actual in (
        from_numpy,
        from_list,
        from_vectors,
        with_int_lengths,
        with_numpy_ints,
    ):
        assert len(actual) == len(expected)
        for exp, act in zip(expected, actual):
            assert [e[1] for e in exp] == [a[1] for a in act]
            np.testing.assert_allclose(
                [float(e[3].score) for e in exp], [float(a[3].score) for a in act]
            )


def test_Speech2Text_batch_decode_keeps_channels(
    asr_config_file_transformer, monkeypatch
):
    """The list path must give the encoder the same samples as a padded batch."""
    model = Speech2Text(asr_train_config=asr_config_file_transformer, beam_size=1)
    encode = Mock(wraps=model.asr_model.encode)
    monkeypatch.setattr(model.asr_model, "encode", encode)
    short = torch.randn(2, 4000).T
    long = torch.randn(6000, 2)

    model([short.numpy(), long])

    encode.assert_called_once()
    batch = encode.call_args.kwargs
    # The batch is sorted by decreasing sample count before encoding.
    assert batch["speech_lengths"].tolist() == [6000, 4000]
    torch.testing.assert_close(batch["speech"][0], long)
    torch.testing.assert_close(batch["speech"][1, :4000], short)
    assert not batch["speech"][1, 4000:].any()


def test_Speech2Text_mixed_channel_counts(asr_config_file_transformer):
    """A mono recording must not be broadcast to the other recording's channels."""
    model = Speech2Text(asr_train_config=asr_config_file_transformer, beam_size=1)
    mono = torch.randn(4000)
    stereo = torch.randn(6000, 2)
    expected = [model(w)[0][2] for w in (mono, stereo)]
    for waves, tokens in [
        ([mono, stereo], expected),
        ([stereo, mono[:, None]], expected[::-1]),
    ]:
        assert [result[0][2] for result in model(waves)] == tokens

    with pytest.raises(ValueError, match="samples"):
        model([torch.zeros(2, 3, 4)])
