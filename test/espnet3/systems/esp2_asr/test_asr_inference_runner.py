"""The ASR runner formats native Speech2Text hypotheses for the contract."""

import numpy as np
import pytest

# Imported here so that its slow first import does not count as test time.
import espnet2.bin.asr_inference  # noqa: F401
from espnet3.systems.esp2_asr.inference import ASRInferenceRunner


@pytest.mark.parametrize("text", [None, "", "  ", "日本語。"])
def test_nbest_preserves_best_text_and_valid_empty_values(text):
    result = ASRInferenceRunner.format_output(
        [(text, [], [], None), ("second", [], [], None)], batched=False
    )
    assert result == {"text": "" if text is None else text}


@pytest.mark.parametrize("result", [None, {}, "text", [()], [[]], ["hello"]])
def test_malformed_nbest_is_not_a_successful_empty_transcription(result):
    with pytest.raises((TypeError, ValueError)):
        ASRInferenceRunner.format_output(result, batched=False)


@pytest.mark.parametrize("text", [0, False, [], 123])
def test_false_values_other_than_none_are_not_coerced_to_empty_text(text):
    with pytest.raises(TypeError, match="must be str"):
        ASRInferenceRunner.forward(
            0,
            dataset=[{"speech": "input"}],
            model=lambda speech: [(text, [], [], None)],
            input_key="speech",
            inference_contract={
                "inputs": {"speech": {"kind": "text"}},
                "outputs": {"text": {"kind": "text"}},
            },
        )


class FakeSpeech2Text:
    """Return native ESPnet2 hypotheses without building a model."""

    def __call__(self, speech):
        """Return one n-best list for each waveform."""
        if isinstance(speech, list):
            return [[("A", [], [], None)], [("B", [], [], None)]]
        return [("ONE", [], [], None)]


def test_asr_runner_formats_single_native_result():
    """Single-item inference extracts the best hypothesis text."""
    dataset = [{"speech": "audio"}]

    result = ASRInferenceRunner.forward(
        0,
        dataset=dataset,
        model=FakeSpeech2Text(),
        input_key="speech",
    )

    assert result == {"text": "ONE"}


def test_asr_runner_formats_batched_native_results():
    """Batched inference preserves the input order."""
    dataset = [{"speech": "audio-a"}, {"speech": "audio-b"}]

    result = ASRInferenceRunner.forward(
        [0, 1],
        dataset=dataset,
        model=FakeSpeech2Text(),
        input_key="speech",
    )

    assert result == [{"text": "A"}, {"text": "B"}]


@pytest.mark.parametrize("batched", [False, True])
def test_asr_forward_validates_after_formatting(batched):
    """Direct calls normalize inputs and validate the final named ASR results."""
    seen = []

    def model(speech):
        seen.append(speech)
        if isinstance(speech, list):
            return [[("  HELLO!  ", [], [], None)] for _ in speech]
        return [("  HELLO!  ", [], [], None)]

    contract = {
        "inputs": {"speech": {"kind": "text", "normalize": ["strip"]}},
        "outputs": {"text": {"kind": "text", "normalize": ["strip", "to_lower"]}},
    }
    result = ASRInferenceRunner.forward(
        [0, 1] if batched else 0,
        dataset=[{"speech": " A ", "utt_id": "a"}, {"speech": " B ", "utt_id": "b"}],
        model=model,
        input_key="speech",
        inference_contract=contract,
    )
    assert seen == ([["A", "B"]] if batched else ["A"])
    expected = {"text": "hello!", "utt_id": "a"}
    assert result == (
        [expected, {"text": "hello!", "utt_id": "b"}] if batched else expected
    )


def test_asr_forward_rejects_invalid_formatted_output():
    """A malformed hypothesis is rejected after the ASR formatter runs."""
    with pytest.raises(TypeError, match="must be str"):
        ASRInferenceRunner.forward(
            0,
            dataset=[{"speech": "input"}],
            model=lambda speech: [(123, [], [], None)],
            input_key="speech",
            inference_contract={
                "inputs": {"speech": {"kind": "text"}},
                "outputs": {"text": {"kind": "text"}},
            },
        )


def test_asr_runner_forward_survives_pickling():
    """Worker serialization preserves the subclass output formatter."""
    import pickle

    forward = pickle.loads(pickle.dumps(ASRInferenceRunner.forward))
    assert forward(
        0, dataset=[{"speech": "audio"}], model=FakeSpeech2Text(), input_key="speech"
    ) == {"text": "ONE"}


def test_asr_runner_preserves_all_channels_for_native_backend():
    """The ESPnet2 adapter changes array layout without selecting a channel."""
    import numpy as np

    source = np.stack([np.full(160, 0.25), np.full(160, 0.75)])
    seen = []

    def backend(speech):
        seen.append(speech)
        return [("ok", [], [], None)]

    result = ASRInferenceRunner.forward(
        0,
        dataset=[{"speech": (16000, source)}],
        model=backend,
        input_key="speech",
        inference_contract={
            "inputs": {"speech": {"kind": "audio", "sample_rate": 16000}},
            "outputs": {"text": {"kind": "text"}},
        },
    )
    assert seen[0].shape == (160, 2)
    np.testing.assert_array_equal(seen[0], source.T)
    assert result["text"] == "ok"


def test_short_batch_retries_in_order_and_preserves_other_errors():
    from espnet2.legacy.nets.pytorch_backend.transformer.subsampling import (
        TooShortUttError,
    )

    calls = []

    def model(speech):
        calls.append(speech)
        if isinstance(speech, list) or speech == "short":
            raise TooShortUttError("too short", 1, 7)
        if speech == "bad":
            raise ValueError("bad input")
        return [(speech, [], [], None)]

    dataset = [{"speech": s} for s in ["first", "short", "last", "bad"]]
    assert ASRInferenceRunner.forward(
        [0, 1, 2], dataset=dataset, model=model, input_key="speech"
    ) == [{"text": "first"}, {"text": " "}, {"text": "last"}]
    assert calls == [["first", "short", "last"], "first", "short", "last"]
    model.nbest = 2
    fallback = ASRInferenceRunner.call_model(
        model, {"speech": "short"}, {}, batched=False, utt_ids=["short"]
    )
    assert len(fallback) == 2
    assert all(hyp[0] == " " and len(hyp) == 4 for hyp in fallback)
    with pytest.raises(ValueError, match="bad input"):
        ASRInferenceRunner.forward(3, dataset=dataset, model=model, input_key="speech")


@pytest.mark.parametrize("with_contract", [False, True])
def test_short_utterance_warning_names_the_utterance(caplog, with_contract):
    from espnet2.legacy.nets.pytorch_backend.transformer.subsampling import (
        TooShortUttError,
    )

    def model(speech):
        raise TooShortUttError("has 3 frames", 3, 7)

    contract = {
        "inputs": {"speech": {"kind": "audio", "sample_rate": 16000}},
        "outputs": {"text": {"kind": "text"}},
    }
    speech = (16000, np.zeros(400, dtype=np.float32))
    with caplog.at_level("WARNING"):
        ASRInferenceRunner.forward(
            0,
            dataset=[{"speech": speech, "utt_id": "spk1-utt7"}],
            model=model,
            input_key="speech",
            inference_contract=contract if with_contract else None,
        )
    assert "Utterance spk1-utt7 has 3 frames" in caplog.text


def test_short_utterance_with_the_standalone_transducer(tmp_path):
    """Its encoder raises a TooShortUttError class of its own."""
    from espnet2.bin.asr_transducer_inference import Speech2Text
    from espnet2.tasks.asr_transducer import ASRTransducerTask

    tokens = tmp_path / "tokens.txt"
    tokens.write_text("\n".join(["<blank>", "a", "b", "<unk>", "<sos/eos>"]) + "\n")
    config = tmp_path / "config.yaml"
    config.write_text(
        "encoder_conf:\n"
        "  main_conf: {}\n"
        "  input_conf: {}\n"
        "  body_conf:\n"
        "  - {block_type: conformer, hidden_size: 4, linear_size: 4,\n"
        "     conv_mod_kernel_size: 3, heads: 2}\n"
    )
    ASRTransducerTask.main(
        cmd=[
            "--config",
            str(config),
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "exp"),
            "--token_list",
            str(tokens),
            "--token_type",
            "char",
        ]
    )
    model = Speech2Text(
        asr_train_config=str(tmp_path / "exp" / "config.yaml"),
        beam_size=1,
        return_decoded_hyp=True,
    )
    result = ASRInferenceRunner.forward(
        0,
        dataset=[{"speech": np.zeros(400, dtype=np.float32)}],
        model=model,
        input_key="speech",
    )
    assert result == {"text": " "}
