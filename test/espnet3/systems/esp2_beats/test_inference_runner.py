"""Tests for the BEATs tokenization runner and its inference contract."""

import logging

import numpy as np
import pytest
from omegaconf import OmegaConf

from espnet3.contract.inference import load_inference_contract
from espnet3.contract.kinds.audio import Audio
from espnet3.systems.esp2_beats.src.inference_runner import BeatsInferenceRunner
from espnet3.systems.esp2_beats.src.tokenization_model import BeatsTokenizationModel
from espnet3.systems.esp2_beats.system import FBANK_KIND_MODULE, ESP2BeatsSystem
from espnet3.utils.config_utils import load_default_config

# ===============================================================
# Test Case Summary
# ===============================================================
#
# hooks
# | Test Name                                      | Description               |
# |------------------------------------------------|---------------------------|
# | test_prepare_model_inputs_unwraps_audio        | Audio -> samples.         |
# | test_format_output_single_and_batched          | Token ids -> target text. |
#
# contract
# | Test Name                                      | Description               |
# |------------------------------------------------|---------------------------|
# | test_template_declares_a_waveform_contract     | TEMPLATE defaults.        |
# | test_fbank_recipes_declare_the_fbank_kind      | waveform_input: false.    |
# | test_custom_speech_contract_is_kept            | Recipe-written contract.  |
#
# forward
# | Test Name                                      | Description               |
# |------------------------------------------------|---------------------------|
# | test_forward_matches_the_model_on_waveforms    | Same ids, index-keyed.    |
# | test_forward_matches_the_model_on_fbank        | Same ids for fbank input. |
# | test_forward_rejects_inputs_of_the_wrong_kind  | Kind / rate / NaN checks. |
# | test_forward_rejects_undeclared_outputs        | Output names are checked. |

# Small random-projection tokenizer to keep CPU tests fast.
RANDOM_CONFIG = {"seed": 45, "embed_dim": 32, "quant_n": 16, "quant_dim": 8}


def _waveform(num_samples, seed=0):
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(num_samples)).astype(np.float32)


def _fbank(num_frames, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((num_frames, 128)).astype(np.float32)


def _inference_config(waveform_input):
    """Return the TEMPLATE inference config for one input mode, unresolved."""
    inference = load_default_config("inference.yaml", "egs3.TEMPLATE.esp2_beats")
    training = OmegaConf.create(
        {
            "iteration": 0,
            "fbank_mean": 0.0,
            "fbank_std": 1.0,
            "waveform_input": waveform_input,
        }
    )
    ESP2BeatsSystem._prepare_configs(
        {"training": training, "inference": inference}, logging.getLogger("test")
    )
    return inference


def _forward(idx, dataset, model, config):
    contract = OmegaConf.to_container(config.contract, resolve=True)
    return BeatsInferenceRunner.forward(
        idx,
        dataset=dataset,
        model=model,
        input_key=config.input_key,
        idx_key=config.idx_key,
        inference_contract=contract,
    )


def _text(codes):
    return " ".join(str(int(code)) for code in codes)


# ---------------------------------------------------------------
# hooks
# ---------------------------------------------------------------


def test_prepare_model_inputs_unwraps_audio():
    samples = _waveform(160)
    feats = _fbank(4)

    single = BeatsInferenceRunner.prepare_model_inputs(
        {"speech": Audio(samples, 16000)}
    )
    batch = BeatsInferenceRunner.prepare_model_inputs(
        {"speech": [Audio(samples, 16000), feats]}
    )

    np.testing.assert_array_equal(single["speech"], samples)
    np.testing.assert_array_equal(batch["speech"][0], samples)
    assert batch["speech"][1] is feats


def test_format_output_single_and_batched():
    assert BeatsInferenceRunner.format_output(np.array([3, 1, 2]), batched=False) == {
        "target": "3 1 2"
    }
    assert BeatsInferenceRunner.format_output(
        [np.array([1]), np.array([4, 5]), np.array([], dtype=np.int64)], batched=True
    ) == [{"target": "1"}, {"target": "4 5"}, {"target": ""}]


# ---------------------------------------------------------------
# contract
# ---------------------------------------------------------------


def test_template_declares_a_waveform_contract():
    config = _inference_config(waveform_input=True)
    raw = OmegaConf.to_container(config, resolve=False)

    assert "output_fn" not in raw and "output_keys" not in raw
    assert raw["input_key"] == "speech" and raw["idx_key"] == "idx"
    assert raw["contract"] == {
        "inputs": {"speech": {"kind": "audio", "sample_rate": 16000, "channels": 1}},
        "outputs": {"target": {"kind": "text"}},
    }
    assert raw["runner"]["_target_"] == (
        "espnet3.systems.esp2_beats.src.inference_runner.BeatsInferenceRunner"
    )
    contract = load_inference_contract(config.contract)
    contract.validate_input_keys(config.input_key)


def test_fbank_recipes_declare_the_fbank_kind():
    config = _inference_config(waveform_input=False)
    raw = OmegaConf.to_container(config.contract, resolve=False)

    assert raw["imports"] == [FBANK_KIND_MODULE]
    assert raw["inputs"] == {"speech": {"kind": "fbank"}}
    assert raw["outputs"] == {"target": {"kind": "text"}}
    # Applying the context twice (e.g. a re-launched rank) changes nothing.
    ESP2BeatsSystem._prepare_configs(
        {"training": OmegaConf.create({"waveform_input": False}), "inference": config},
        logging.getLogger("test"),
    )
    assert OmegaConf.to_container(config.contract, resolve=False) == raw
    contract = load_inference_contract(config.contract)
    assert [(field.name, field.kind) for field in contract.inputs] == [
        ("speech", "fbank")
    ]


def test_custom_speech_contract_is_kept():
    inference = OmegaConf.create(
        {
            "waveform_input": "???",
            "contract": {
                "imports": ["src.contracts"],
                "inputs": {"speech": {"kind": "my_features"}},
                "outputs": {"target": {"kind": "text"}},
            },
        }
    )
    before = OmegaConf.to_container(inference.contract)

    ESP2BeatsSystem._prepare_configs(
        {
            "training": OmegaConf.create({"waveform_input": False}),
            "inference": inference,
        },
        logging.getLogger("test"),
    )

    assert OmegaConf.to_container(inference.contract) == before


# ---------------------------------------------------------------
# forward
# ---------------------------------------------------------------


def test_forward_matches_the_model_on_waveforms():
    config = _inference_config(waveform_input=True)
    model = BeatsTokenizationModel(tokenizer_config=RANDOM_CONFIG, waveform_input=True)
    dataset = [{"speech": _waveform(n, seed=n)} for n in (16000, 9600, 12800)]
    expected = [_text(model(item["speech"])) for item in dataset]

    single = _forward(1, dataset, model, config)
    batch = _forward([0, 1, 2], dataset, model, config)

    # Keyed by dataset index, like the targets the training dataset joins.
    assert single == {"target": expected[1], "idx": "1"}
    assert batch == [
        {"target": target, "idx": str(index)} for index, target in enumerate(expected)
    ]
    assert all(len(target.split()) > 0 for target in expected)


def test_forward_matches_the_model_on_fbank():
    config = _inference_config(waveform_input=False)
    model = BeatsTokenizationModel(tokenizer_config=RANDOM_CONFIG, waveform_input=False)
    dataset = [{"speech": _fbank(n, seed=n)} for n in (96, 64)]
    expected = [_text(model(item["speech"])) for item in dataset]

    batch = _forward([0, 1], dataset, model, config)

    assert batch == [
        {"target": target, "idx": str(index)} for index, target in enumerate(expected)
    ]
    # One code per 16x16 patch: (frames // 16) * (128 // 16).
    assert [len(target.split()) for target in expected] == [48, 32]


@pytest.mark.parametrize(
    "waveform_input, item, error",
    [
        (True, _fbank(96), TypeError),  # 2-D features are not mono audio
        (True, np.array([0.0, np.nan], dtype=np.float32), ValueError),
        (True, "not-a-file.wav", Exception),
        (False, _waveform(16000), TypeError),
        (False, np.full((96, 128), np.inf, dtype=np.float32), TypeError),
    ],
)
def test_forward_rejects_inputs_of_the_wrong_kind(waveform_input, item, error):
    config = _inference_config(waveform_input=waveform_input)

    def model(speech):
        pytest.fail("the model must not be called with unchecked input")

    with pytest.raises(error):
        _forward(0, [{"speech": item}], model, config)


def test_forward_rejects_undeclared_outputs(monkeypatch):
    config = _inference_config(waveform_input=True)
    monkeypatch.setattr(
        BeatsInferenceRunner,
        "format_output",
        staticmethod(lambda result, *, batched: {"hyp": "1 2"}),
    )

    with pytest.raises(ValueError, match="Undeclared inference output"):
        _forward(0, [{"speech": _waveform(1600)}], lambda speech: [1, 2], config)
