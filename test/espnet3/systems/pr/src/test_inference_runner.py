"""Unit tests for PRInferenceRunner's single-item-only contract.

PhoneticXeus's CNN frontend normalizes over the whole input tensor, so a
batched call's result would depend on what it happened to be batched with.
``conf/inference.yaml`` sets ``batch_size: null`` to keep every call
single-item, but the runner itself must also refuse a batched call rather
than silently misbehave if that setting is ever dropped or overridden.
"""

import numpy as np
import pytest

from espnet3.contract.kinds.audio import Audio
from espnet3.systems.pr.src.inference_runner import PRInferenceRunner


def _audio(length: int = 16000) -> Audio:
    return Audio(np.zeros(length, dtype=np.float32), 16000)


def test_prepare_model_inputs_unwraps_a_single_item_audio():
    inputs = {"speech": _audio()}

    prepared = PRInferenceRunner.prepare_model_inputs(inputs)

    assert isinstance(prepared["speech"], np.ndarray)
    assert prepared["speech"].shape == (16000,)


def test_prepare_model_inputs_rejects_a_batch_before_reading_array():
    # A batched call hands speech as a list of Audio, not a single Audio;
    # this must raise the same clear error prepare_model_inputs and
    # format_output agree on, not an unrelated AttributeError from calling
    # .array on a list.
    inputs = {"speech": [_audio(), _audio()]}

    with pytest.raises(ValueError, match="batch_size: null"):
        PRInferenceRunner.prepare_model_inputs(inputs)


def test_format_output_returns_hyp_and_tokens_unchanged():
    result = {"hyp": "sil kae t", "tokens": "sil/k/ae/t"}

    assert PRInferenceRunner.format_output(result, batched=False) == result


def test_format_output_rejects_a_batched_call():
    with pytest.raises(ValueError, match="batch_size: null"):
        PRInferenceRunner.format_output({"hyp": "x", "tokens": "x"}, batched=True)
