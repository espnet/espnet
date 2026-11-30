"""Tests for the SOT preprocessor in espnet3/systems/esp2_s2t/src/sot/."""

import argparse

import numpy as np
import pytest

pytest.importorskip("whisper")

from espnet3.systems.esp2_s2t.src.sot import preprocessor as pp  # noqa: E402

_TOKENS = None


def _token_list(extra=()):
    """Return the Whisper vocabulary plus any symbols that the test adds.

    The preprocessor gives a symbol that the vocabulary does not have the next free
    id. Unless the test extends the list, this id is one past the end of the list.
    """
    global _TOKENS
    if _TOKENS is None:
        from espnet2.text.whisper_token_id_converter import (
            OpenAIWhisperTokenIDConverter,
        )

        vocab = OpenAIWhisperTokenIDConverter(
            "whisper_multilingual", "en", task="transcribe"
        ).tokenizer.tokenizer.get_vocab()
        tokens = [None] * len(vocab)
        for token, idx in vocab.items():
            tokens[idx] = token
        _TOKENS = tokens
    return _TOKENS + list(extra)


def _build(token_list=None, **kwargs):
    """Build the preprocessor with the released checkpoint's symbol by default.

    The class has no default symbol, because the symbol depends on the checkpoint.
    So the tests pass the symbol that the token list above was built with.
    """
    options = dict(
        train=False,
        token_type="whisper_multilingual",
        token_list=token_list if token_list is not None else _token_list(),
        bpemodel="whisper_multilingual",
        speaker_change_symbol="????",
        notime_symbol="<|notimestamps|>",
        first_time_symbol="<|0.00|>",
        last_time_symbol="<|30.00|>",
        speech_length=30,
        speech_resolution=0.02,
        fs=16000,
        time_apply_prob=1.0,
    )
    options.update(kwargs)
    return pp.SotS2TPreprocessor(**options)


_LINE = "<|0.00|> one<|1.00|> ???? <|1.20|> two<|2.00|>"


def _run(preprocessor, text=_LINE):
    return preprocessor(
        "utt-0",
        {
            "speech": np.zeros(16000 * 5, dtype=np.float32),
            "text": text,
            "text_prev": "<|nospeech|>",
            "text_ctc": "<|nospeech|>",
        },
    )


@pytest.mark.execution_timeout(120)
def test_the_target_begins_with_the_language_and_task_symbols():
    """The training target starts with the <|en|> and <|transcribe|> symbols.

    Decoding starts with this prefix, so training must produce the same prefix.
    """
    tokens = _token_list()
    out = _run(_build())
    assert [tokens[i] for i in out["text"][:2]] == ["<|en|>", "<|transcribe|>"]


@pytest.mark.execution_timeout(120)
def test_a_text_that_already_has_the_prompt_gets_it_once():
    """A corpus built before the preprocessor added the prompt still works.

    Its text already starts with <|en|><|transcribe|>, and the target must have
    these two symbols only once.
    """
    preprocessor = _build()
    old = _run(preprocessor, text="<|en|><|transcribe|>" + _LINE)["text"]
    new = _run(preprocessor)["text"]
    assert old.tolist() == new.tolist()


@pytest.mark.execution_timeout(120)
def test_an_empty_text_gets_no_language_and_task_symbols():
    """An empty text stays empty, so a target never has the prompt alone."""
    out = _run(_build(), text="")
    assert out["text"].tolist() == []


@pytest.mark.execution_timeout(120)
def test_the_separator_survives_as_one_token():
    """The separator "????" is encoded as one token, id 25629.

    Without sot=True, the BPE splits "????" into two ordinary tokens.
    """
    assert 25629 in _run(_build())["text"].tolist()


@pytest.mark.execution_timeout(120)
def test_no_notimestamps_is_injected_when_the_line_has_timestamps():
    """The target has no <|notimestamps|> token when the text has timestamps.

    The base class adds this token at the start. A target cannot have both
    timestamps and <|notimestamps|>.
    """
    assert 50363 not in _run(_build())["text"].tolist()


@pytest.mark.execution_timeout(120)
def test_speech_leaves_one_dimensional():
    """The preprocessor returns the speech as a one-dimensional array.

    A Whisper encoder without a frontend passes the raw tensor to torch.stft, which
    rejects a trailing channel axis.
    """
    assert _run(_build())["speech"].ndim == 1


@pytest.mark.execution_timeout(120)
def test_the_utterance_id_never_reaches_the_model():
    """The preprocessor removes utt_id from its output and keeps the input unchanged.

    A dataset item has utt_id for inference, and training does not use it. If it
    stayed in, it would be passed to the collate function and to the model's
    forward as a keyword that the model does not take.
    """
    preprocessor = _build()
    sample = {
        "utt_id": "EN2002a-0.37-11.83",
        "speech": np.zeros(16000, dtype=np.float32),
        "text": _LINE,
        "text_prev": "<|nospeech|>",
        "text_ctc": "<|nospeech|>",
    }
    out = preprocessor("utt-0", sample)
    assert "utt_id" not in out
    assert "utt_id" in sample


@pytest.mark.execution_timeout(120)
def test_a_configured_separator_other_than_the_default_is_honoured():
    tokens = _token_list(extra=["@@"])
    out = _run(
        _build(token_list=tokens, speaker_change_symbol="@@"),
        "<|0.00|> one<|1.00|> @@ <|1.20|> two<|2.00|>",
    )
    assert "@@" in [tokens[i] for i in out["text"].tolist()]


@pytest.mark.execution_timeout(120)
def test_a_separator_the_token_list_disagrees_about_is_rejected():
    """The preprocessor raises ValueError when the token list lacks the separator.

    A corpus and a vocabulary built with different separators raise no error. The
    whole recipe is designed around this problem.

    sot=True makes any string tokenize to one id, so a check for a single token
    cannot find the problem. Only a check of the token list can find it.
    """
    with pytest.raises(ValueError, match="token list holds"):
        # The list has no "@@" row, so the sot tokenizer puts it one past the end.
        _build(speaker_change_symbol="@@")


@pytest.mark.execution_timeout(600)
def test_a_target_from_this_preprocessor_gives_the_model_a_finite_loss():
    """A target from this preprocessor gives the model a finite loss.

    This is the cheapest check that the preprocessor, the model and the loss work
    together. The other tests here check one component each. This test catches a
    mismatch between components, and such mismatches cause expensive problems.
    """
    import torch

    from espnet2.tasks.s2t import S2TTask

    tokens = _token_list()
    preprocessor = _build(train=True)
    batch = [
        _run(preprocessor, _LINE),
        _run(preprocessor, _LINE),
    ]

    args = S2TTask.get_default_config()
    args.update(
        token_list=list(tokens),
        frontend=None,
        input_size=1,
        specaug=None,
        normalize=None,
        encoder="whisper",
        encoder_conf={"whisper_model": "tiny", "dropout_rate": 0.0},
        decoder="whisper",
        decoder_conf={"whisper_model": "tiny"},
        model_conf={
            "ctc_weight": 0.0,
            "sym_blank": "<|translate|>",
            "sym_sos": "<|startoftranscript|>",
            "sym_eos": "<|endoftext|>",
            "sym_sop": "<|startofprev|>",
            "sym_na": "<|nospeech|>",
        },
    )
    model = S2TTask.build_model(argparse.Namespace(**args))

    def stack(key):
        values = [torch.tensor(sample[key]) for sample in batch]
        lengths = torch.tensor([len(v) for v in values])
        width = int(lengths.max())
        padded = torch.zeros(len(values), width, dtype=values[0].dtype)
        for i, value in enumerate(values):
            padded[i, : len(value)] = value
        return padded, lengths

    speech, speech_lengths = stack("speech")
    text, text_lengths = stack("text")
    text_prev, text_prev_lengths = stack("text_prev")
    text_ctc, text_ctc_lengths = stack("text_ctc")

    loss, _, _ = model(
        speech=speech,
        speech_lengths=speech_lengths,
        text=text,
        text_lengths=text_lengths,
        text_prev=text_prev,
        text_prev_lengths=text_prev_lengths,
        text_ctc=text_ctc,
        text_ctc_lengths=text_ctc_lengths,
    )
    assert torch.isfinite(loss), loss


@pytest.mark.execution_timeout(900)
def test_a_separator_the_vocabulary_lacks_grows_the_model_by_one_trainable_row():
    """A separator that Whisper lacks adds one trainable row to the model.

    A symbol that Whisper already has needs no new row. A symbol that it lacks is
    appended to the token list, so the model has one more row than the pretrained
    embedding. With load_origin_token_embedding at its default False, this size
    difference discards all 51865 pretrained rows without an error. With it True,
    the pretrained rows must stay unchanged, and the appended row must still learn.
    """
    import torch
    import whisper

    from espnet2.tasks.s2t import S2TTask

    separator = "<sc>"
    tokens = _token_list(extra=[separator])
    assert len(tokens) == 51866

    preprocessor = _build(
        token_list=tokens, speaker_change_symbol=separator, train=True
    )
    assert preprocessor.speaker_change_id == 51865

    sample = _run(
        preprocessor,
        f"<|0.00|> one<|1.00|> {separator} <|1.20|> two<|2.00|>",
    )
    assert sample["text"].tolist().count(51865) == 1

    args = S2TTask.get_default_config()
    args.update(
        token_list=list(tokens),
        frontend=None,
        input_size=1,
        specaug=None,
        normalize=None,
        encoder="whisper",
        encoder_conf={"whisper_model": "tiny", "dropout_rate": 0.0},
        decoder="whisper",
        decoder_conf={
            "whisper_model": "tiny",
            "load_origin_token_embedding": True,
        },
        model_conf={
            "ctc_weight": 0.0,
            "sym_blank": "<|translate|>",
            "sym_sos": "<|startoftranscript|>",
            "sym_eos": "<|endoftext|>",
            "sym_sop": "<|startofprev|>",
            "sym_na": "<|nospeech|>",
        },
    )
    model = S2TTask.build_model(argparse.Namespace(**args))

    embedding = model.decoder.decoders.token_embedding
    assert embedding.num_embeddings == 51866
    pretrained = whisper.load_model("tiny", device="cpu").decoder.token_embedding
    assert torch.equal(
        embedding.weight[:51865].float().cpu(), pretrained.weight.float().cpu()
    )
    # The id of the appended row must not be one of the special symbol ids.
    assert 51865 not in (model.blank_id, model.sos, model.eos, model.sop, model.na)

    batch = [sample, sample]

    def stack(key):
        values = [torch.tensor(s[key]) for s in batch]
        lengths = torch.tensor([len(v) for v in values])
        padded = torch.zeros(len(values), int(lengths.max()), dtype=values[0].dtype)
        for i, value in enumerate(values):
            padded[i, : len(value)] = value
        return padded, lengths

    speech, speech_lengths = stack("speech")
    text, text_lengths = stack("text")
    text_prev, text_prev_lengths = stack("text_prev")
    text_ctc, text_ctc_lengths = stack("text_ctc")

    loss, _, _ = model(
        speech=speech,
        speech_lengths=speech_lengths,
        text=text,
        text_lengths=text_lengths,
        text_prev=text_prev,
        text_prev_lengths=text_prev_lengths,
        text_ctc=text_ctc,
        text_ctc_lengths=text_ctc_lengths,
    )
    assert torch.isfinite(loss), loss

    loss.backward()
    assert embedding.add_emb.weight.grad is not None
    assert embedding.add_emb.weight.grad.abs().sum() > 0
