"""Tests for the SVS inference runner under the template's contract."""

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from espnet3.contract.inference import load_inference_contract
from espnet3.contract.kinds.audio import Audio
from espnet3.systems.esp2_svs.src.inference_runner import SVSInferenceRunner

TEMPLATE_INFERENCE = (
    Path(__file__).resolve().parents[4] / "egs3/TEMPLATE/esp2_svs/conf/inference.yaml"
)
LABEL = (np.array([[0.0, 0.1], [0.1, 0.3]]), ["y", "v"])
SCORE = (59, [[0.0, 0.3, "y_v", 60, "y_v"]])


class FakeSingingGenerate:
    """Stands in for SingingGenerate: records its inputs, returns a waveform."""

    def __init__(self):
        self.calls = []

    def __call__(self, text, sids):
        self.calls.append({"text": text, "sids": sids})
        return {"wav": torch.full((441,), 0.5), "feat_gen": torch.zeros(1, 80)}


def _forward(item, model):
    config = OmegaConf.load(TEMPLATE_INFERENCE)
    contract = load_inference_contract(config.contract)
    return SVSInferenceRunner.forward(
        0,
        dataset=[item],
        model=model,
        input_key=list(config.input_key),
        inference_contract=contract,
    )


def test_prepare_model_inputs_rebuilds_the_singing_generate_payload():
    inputs = SVSInferenceRunner.prepare_model_inputs(
        {"label": LABEL, "score": SCORE, "sids": 7}
    )
    assert inputs["text"] == {"label": LABEL, "score": SCORE}
    assert inputs["sids"].dtype == np.int64
    assert inputs["sids"].tolist() == [7]


def test_batched_calls_are_refused():
    with pytest.raises(ValueError, match="batch_size: null"):
        SVSInferenceRunner.prepare_model_inputs(
            {"label": [LABEL], "score": [SCORE], "sids": [7]}
        )
    with pytest.raises(ValueError, match="batch_size: null"):
        SVSInferenceRunner.format_output([{"wav": torch.zeros(4)}], batched=True)


def test_forward_checks_inputs_and_returns_the_waveform_at_44k():
    model = FakeSingingGenerate()
    item = {
        "utt_id": "utt1",
        "text": "y v",
        "label": LABEL,
        "score": SCORE,
        "sids": 7,
        "singing": np.zeros(441, dtype=np.float32),
        "wav_path": "utt1.wav",
    }
    output = _forward(item, model)

    (call,) = model.calls
    assert call["text"]["label"] is LABEL
    assert call["text"]["score"] is SCORE
    assert call["sids"].tolist() == [7]
    assert sorted(output) == ["utt_id", "wav"]
    assert output["utt_id"] == "utt1"
    assert isinstance(output["wav"], Audio)
    assert output["wav"].rate == 44100
    assert np.allclose(output["wav"].array, 0.5)


def test_forward_rejects_a_label_of_the_wrong_kind():
    item = {"utt_id": "u", "label": "0.0 0.1 y", "score": SCORE, "sids": 7}
    with pytest.raises(TypeError, match="'label'"):
        _forward(item, FakeSingingGenerate())
