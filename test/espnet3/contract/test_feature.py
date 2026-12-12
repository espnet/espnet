"""Tests for the built-in feature kind."""

import numpy as np
import pytest

from espnet3.contract import KINDS, Field
from espnet3.contract.data import DatasetContractError, check_item


def _check(value, output=False):
    return KINDS["feature"].check(value, Field("pitch", "feature"), None, output=output)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_float_matrix_is_returned_unchanged(dtype):
    pitch = np.zeros((90, 1), dtype=dtype)
    assert _check(pitch) is pitch


@pytest.mark.parametrize(
    "value, match",
    [
        (np.zeros(90), r"given as an array of shape \(90,\)"),
        (np.zeros((90, 1, 1)), r"given as an array of shape \(90, 1, 1\)"),
        (np.zeros((90, 1), dtype=np.int64), r"shape \(90, 1\), must be a"),
        ([[0.0]], "given as list"),
        (np.full((2, 1), np.inf), "must hold finite values"),
        (np.full((2, 1), np.nan), "must hold finite values"),
    ],
)
def test_other_forms_are_rejected(value, match):
    with pytest.raises(TypeError, match=match):
        _check(value)


def test_a_hook_result_is_named_as_returned():
    with pytest.raises(TypeError, match="'pitch' returned as"):
        _check(np.zeros(3), output=True)


def test_dataset_item_check_uses_the_kind():
    fields = (Field("feats", "feature"),)
    check_item(fields, {"feats": np.zeros((4, 80), dtype=np.float32)}, "item")
    with pytest.raises(DatasetContractError, match="'feats' is declared feature"):
        check_item(fields, {"feats": np.zeros(4)}, "item")
