"""Tests for the ``fbank`` kind declared by fbank-input BEATs recipes."""

import numpy as np
import pytest
import torch

from espnet3.contract import KINDS, Field
from espnet3.contract.data import DatasetContractError, check_item
from espnet3.systems.esp2_beats.src.kinds import NUM_MEL_BINS, FbankKind

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                 | Description                    |
# |-------------------------------------------|--------------------------------|
# | test_fbank_kind_is_registered             | Import registers `fbank`.      |
# | test_check_returns_the_features_unchanged | Arrays and tensors, same dtype.|
# | test_check_rejects_invalid_features       | Shape, dtype, NaN, non-arrays. |
# | test_num_mel_bins_option                  | Per-field bin count.           |
# | test_a_list_of_features_is_a_batch        | Batch detection.               |
# | test_dataset_item_check_uses_the_kind     | Waveform in an fbank field.    |


def _fbank(num_frames=20, bins=NUM_MEL_BINS, dtype=np.float32):
    rng = np.random.default_rng(0)
    return rng.standard_normal((num_frames, bins)).astype(dtype)


def test_fbank_kind_is_registered():
    assert isinstance(KINDS["fbank"], FbankKind)
    assert Field("speech", "fbank").kind == "fbank"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_check_returns_the_features_unchanged(dtype):
    field = Field("speech", "fbank")
    feats = _fbank(dtype=dtype)

    checked = FbankKind().check(feats, field, None, output=False)
    from_tensor = FbankKind().check(torch.from_numpy(feats), field, None, output=False)

    assert checked is feats
    assert from_tensor.dtype == dtype
    np.testing.assert_array_equal(from_tensor, feats)


@pytest.mark.parametrize(
    "value, message",
    [
        (np.zeros(16000, dtype=np.float32), "needs \\(num_frames, 128\\)"),
        (np.zeros((20, 80), dtype=np.float32), "needs \\(num_frames, 128\\)"),
        (np.zeros((2, 20, 128), dtype=np.float32), "needs \\(num_frames, 128\\)"),
        (np.zeros((20, 128), dtype=np.complex64), "real numbers"),
        (np.full((20, 128), np.nan, dtype=np.float32), "NaN or Inf"),
        (np.full((20, 128), np.inf, dtype=np.float32), "NaN or Inf"),
        ("dump/fbank/feats.ark:12", "must be an array"),
        ([[0.0] * 128], "must be an array"),
    ],
)
def test_check_rejects_invalid_features(value, message):
    field = Field("speech", "fbank")

    with pytest.raises(TypeError, match=message):
        FbankKind().check(value, field, None, output=False)
    assert FbankKind().accepts(value, field) is False


def test_num_mel_bins_option():
    field = Field("speech", "fbank", options={"num_mel_bins": 80})

    assert FbankKind().accepts(_fbank(bins=80), field) is True
    assert FbankKind().accepts(_fbank(bins=128), field) is False
    with pytest.raises(ValueError, match="positive integer"):
        Field("speech", "fbank", options={"num_mel_bins": -1})
    with pytest.raises(ValueError, match="Unknown FbankKind option"):
        Field("speech", "fbank", options={"sample_rate": 16000})


def test_a_list_of_features_is_a_batch():
    field = Field("speech", "fbank")

    assert FbankKind().is_batch([_fbank(), _fbank(10)], field, None) is True
    assert FbankKind().is_batch(_fbank(), field, None) is False


def test_dataset_item_check_uses_the_kind():
    fields = (Field("speech", "fbank"),)

    check_item(fields, {"speech": _fbank()}, "train[0]")
    with pytest.raises(DatasetContractError, match="declared fbank"):
        check_item(fields, {"speech": np.zeros(16000, dtype=np.float32)}, "train[0]")
