"""Tests for the SVS training preprocessor."""

import numpy as np

from espnet2.train.preprocessor import SVSPreprocessor as ESPnet2SVSPreprocessor
from espnet3.systems.esp2_svs.src.preprocessor import SVSPreprocessor

TOKENS = ["<blank>", "<unk>", "SP", "y", "v", "<sos/eos>"]


def _item(sids):
    return {
        "text": "y v SP",
        "singing": np.linspace(-0.5, 0.5, 22050, dtype=np.float32),
        "label": (np.array([[0.0, 0.1], [0.1, 0.3], [0.3, 0.5]]), ["y", "v", "SP"]),
        "score": (60, [[0.0, 0.3, "y_v", 60, "y_v"], [0.3, 0.5, "SP", 0, "SP"]]),
        "sids": sids,
    }


def _kwargs():
    return {
        "train": True,
        "token_type": "phn",
        "token_list": TOKENS,
        "fs": 44100,
        "hop_length": 512,
    }


def test_integer_sids_becomes_the_espnet2_array():
    out = SVSPreprocessor(train=False, fs=44100)("utt1", {"sids": 3})
    assert out["sids"].dtype == np.int64
    assert out["sids"].tolist() == [3]


def test_output_matches_espnet2_given_its_sids_array():
    ours = SVSPreprocessor(**_kwargs())("utt1", _item(3))
    expected = ESPnet2SVSPreprocessor(**_kwargs())(
        "utt1", _item(np.array([3], dtype=np.int64))
    )
    assert sorted(ours) == sorted(expected)
    for key, value in expected.items():
        assert ours[key].dtype == value.dtype, key
        np.testing.assert_array_equal(ours[key], value, err_msg=key)


def test_the_callers_item_is_not_modified():
    item = _item(3)
    SVSPreprocessor(**_kwargs())("utt1", item)
    assert item["sids"] == 3
