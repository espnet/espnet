"""Tests for the evaluation helpers of the spoken dialogue demo."""

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ASR1 = Path(__file__).resolve().parents[3] / "egs2" / "TEMPLATE" / "asr1"
JUDGES = ("espnet", "owsm", "whisper")


def _judge(name, counts):
    """Return a stand-in for a VERSA metric that gives fixed (D, I, S, C) counts."""
    keys = ("delete", "insert", "replace", "equal")

    def metric(args, audio, reference, fs):
        return {
            f"{name}_{unit}_{key}": count
            for unit in ("wer", "cer")
            for key, count in zip(keys, counts)
        }

    return metric


@pytest.fixture
def tts_intelligibility(monkeypatch):
    """Return a function that runs the helper with the given edit counts."""
    monkeypatch.syspath_prepend(str(ASR1))
    module = importlib.import_module("pyscripts.utils.dialog_eval.TTS_intelligibility")
    for name in JUDGES:
        monkeypatch.setattr(module, f"{name}_wer_args", dict)
    for package in ("versa", "versa.corpus_metrics"):
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))

    def run(*counts):
        for name, count in zip(JUDGES, counts):
            versa = types.ModuleType(f"versa.corpus_metrics.{name}_wer")
            setattr(versa, f"{name}_levenshtein_metric", _judge(name, count))
            monkeypatch.setitem(sys.modules, versa.__name__, versa)
        audio = (16000, np.zeros(16000, dtype=np.int16))
        return module.handle_espnet_TTS_intelligibility(audio, "text").splitlines()

    return run


def test_tts_intelligibility_divides_by_the_llm_output_length(tts_intelligibility):
    # 4 reference tokens each: no error, one deletion, two insertions
    assert tts_intelligibility((0, 0, 0, 4), (1, 0, 0, 3), (0, 2, 0, 4)) == [
        "ESPnet WER: 0.00",
        "ESPnet CER: 0.00",
        "OWSM WER: 25.00",
        "OWSM CER: 25.00",
        "Whisper WER: 50.00",
        "Whisper CER: 50.00",
    ]


def test_tts_intelligibility_without_reference_tokens(tts_intelligibility):
    # The LLM output is empty: the judges recognize nothing or only insertions
    lines = tts_intelligibility((0, 0, 0, 0), (0, 3, 0, 0), (0, 0, 0, 0))
    assert [line.split(": ")[1] for line in lines] == ["N/A"] * 6
