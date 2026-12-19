"""Tests for the svs_label and svs_score contract kinds."""

import numpy as np
import pytest

import espnet3.systems.esp2_gan_svs.src.contracts  # noqa: F401
from espnet3.contract import KINDS, Field
from espnet3.contract.data import DatasetContractError, check_item

LABEL = (np.array([[0.0, 0.1], [0.1, 0.3]]), ["y", "v"])
SCORE = (59, [[0.0, 0.3, "y_v", 60, "y_v"], [0.3, 0.5, "SP", 0, "SP"]])


def _check(kind, value):
    return KINDS[kind].check(value, Field("x", kind), None, output=False)


def test_valid_values_are_returned_unchanged():
    assert _check("svs_label", LABEL) is LABEL
    assert _check("svs_score", SCORE) is SCORE


@pytest.mark.parametrize(
    "value",
    [
        "0.0 0.1 y",
        (np.array([0.0, 0.1]), ["y"]),
        (np.array([[0, 1]]), ["y"]),
        (np.array([[0.0, np.nan]]), ["y"]),
        (np.array([[0.0, 0.1]]), ("y",)),
        (np.array([[0.0, 0.1]]), [1]),
        (np.array([[0.0, 0.1]]), ["y", "v"]),
    ],
)
def test_label_rejects_other_forms(value):
    with pytest.raises(TypeError):
        _check("svs_label", value)


@pytest.mark.parametrize(
    "value",
    [
        '{"tempo": 59, "note": []}',
        (True, []),
        (59, ()),
        (59, [[0.0, 0.3, "y_v", 60]]),
        (59, [[0.0, "0.3", "y_v", 60, "y_v"]]),
        (59, [[0.0, 0.3, "y_v", 60.0, "y_v"]]),
        (59, [[0.0, 0.3, None, 60, "y_v"]]),
    ],
)
def test_score_rejects_other_forms(value):
    with pytest.raises(TypeError):
        _check("svs_score", value)


def test_a_list_of_values_is_a_batch():
    field = Field("label", "svs_label")
    assert not KINDS["svs_label"].is_batch(LABEL, field, None)
    assert KINDS["svs_label"].is_batch([LABEL, LABEL], field, None)


def test_dataset_item_check_uses_the_kinds():
    fields = (Field("label", "svs_label"), Field("score", "svs_score"))
    check_item(fields, {"label": LABEL, "score": SCORE}, "item")
    with pytest.raises(DatasetContractError, match="'score' is declared svs_score"):
        check_item(fields, {"label": LABEL, "score": "{}"}, "item")
