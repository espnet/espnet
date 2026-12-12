"""Tests for the leaderboard row conversion (no network access)."""

import json
from pathlib import Path

import pytest

from espnet3.publication.leaderboard import (
    LeaderboardError,
    list_test_sets,
    metrics_to_row,
    read_metrics,
    read_num_params,
)

DATA = Path(__file__).parent / "leaderboard_data"
RAWNET3 = "espnet/voxcelebs12_rawnet3_espnet3"
BSRNN = "espnet/urgent25_snoar_supervised_commercial_bsrnn"


def load_fixture(model_id):
    return (DATA / f"{model_id.split('/')[1]}.metrics.json").read_text()


# --------------------------------------------------------------------------- #
# The two published models
# --------------------------------------------------------------------------- #
def test_rawnet3_row():
    metrics = read_metrics(load_fixture(RAWNET3))
    readme = "- Total parameters: `28,532,866`\n"
    row = metrics_to_row(RAWNET3, metrics, {"system": "esp2_spk"}, readme)
    assert row == {
        "model_id": RAWNET3,
        "system": "esp2_spk",
        "params": "29",
        "url": "https://huggingface.co/" + RAWNET3,
        "vox1_o:EER": 0.755,
        "vox1_o:minDCF": 0.06078,
    }
    assert list(row)[0] == "model_id"  # the Space renders column 1 as a link


def test_bsrnn_row():
    metrics = read_metrics(load_fixture(BSRNN))
    row = metrics_to_row(BSRNN, metrics, {"system": None})
    assert (row["params"], row["system"]) == ("", "")
    assert {k: v for k, v in row.items() if ":" in k} == {
        "dev:pesq_wb": 1.638,
        "dev:si_sdr": 8.681,
        "dev:stoi": 0.819,
    }


# --------------------------------------------------------------------------- #
# metrics.json problems
# --------------------------------------------------------------------------- #
def test_missing_metrics_json():
    with pytest.raises(LeaderboardError, match="no metrics.json"):
        read_metrics(None)


@pytest.mark.parametrize("text", ["", "  \n"])
def test_empty_metrics_json(text):
    with pytest.raises(LeaderboardError, match="empty"):
        read_metrics(text)


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_metrics_json_that_is_not_an_object(text):
    with pytest.raises(LeaderboardError, match="JSON"):
        read_metrics(text)


def test_metrics_json_with_no_scores():
    with pytest.raises(LeaderboardError, match="no scores"):
        metrics_to_row(RAWNET3, read_metrics("{}"))


@pytest.mark.parametrize("value", ["0.755", None, True, float("nan"), [0.7]])
def test_non_numeric_value(value):
    metrics = {"m.EER": {"vox1_o": {"EER": value}}}
    with pytest.raises(LeaderboardError, match="vox1_o:EER"):
        metrics_to_row(RAWNET3, metrics)


def test_integer_value_becomes_float():
    row = metrics_to_row(RAWNET3, {"m.N": {"vox1_o": {"trials": 37611}}})
    assert row["vox1_o:trials"] == 37611.0


@pytest.mark.parametrize(
    "metrics",
    [
        {"m.EER": {"vox1:o": {"EER": 0.7}}},
        {"m.EER": {"vox1_o": {"E:ER": 0.7}}},
    ],
)
def test_name_with_colon_is_rejected(metrics):
    with pytest.raises(LeaderboardError, match="':'"):
        metrics_to_row(RAWNET3, metrics)


def test_same_column_from_two_metrics_is_rejected():
    metrics = {
        "a.EER": {"vox1_o": {"EER": 0.7}},
        "b.EER": {"vox1_o": {"EER": 0.8}},
    }
    with pytest.raises(LeaderboardError, match="more than one metric"):
        metrics_to_row(RAWNET3, metrics)


@pytest.mark.parametrize(
    "metrics",
    [{"m.EER": [0.7]}, {"m.EER": {"vox1_o": 0.7}}],
)
def test_malformed_nesting_is_rejected(metrics):
    with pytest.raises(LeaderboardError, match="metrics.json"):
        metrics_to_row(RAWNET3, metrics)


@pytest.mark.parametrize("model_id", ["model", "a/b/c", ""])
def test_bad_model_id(model_id):
    with pytest.raises(LeaderboardError, match="namespace/name"):
        metrics_to_row(model_id, {"m.EER": {"vox1_o": {"EER": 0.7}}})


# --------------------------------------------------------------------------- #
# Two test sets in one file
# --------------------------------------------------------------------------- #
TWO_SETS = {
    "m.EER": {"vox1_o": {"EER": 0.755}, "vox1_e": {"EER": 0.9}},
    "m.MinDCF": {"vox1_o": {"minDCF": 0.06}, "vox1_e": {"minDCF": 0.07}},
}


def test_two_test_sets_give_columns_for_both():
    row = metrics_to_row(RAWNET3, read_metrics(json.dumps(TWO_SETS)))
    assert [k for k in row if ":" in k] == [
        "vox1_e:EER",
        "vox1_e:minDCF",
        "vox1_o:EER",
        "vox1_o:minDCF",
    ]
    assert list_test_sets(TWO_SETS) == ["vox1_o", "vox1_e"]


def test_two_test_sets_restricted_to_one():
    row = metrics_to_row(RAWNET3, TWO_SETS, test_sets=["vox1_o"])
    assert [k for k in row if ":" in k] == ["vox1_o:EER", "vox1_o:minDCF"]


def test_restriction_to_an_absent_test_set():
    with pytest.raises(LeaderboardError, match="vox1_h"):
        metrics_to_row(RAWNET3, TWO_SETS, test_sets=["vox1_h"])


# --------------------------------------------------------------------------- #
# Parameter count
# --------------------------------------------------------------------------- #
def test_num_params_from_meta_wins_over_readme():
    readme = "- Total parameters: `28,532,866`"
    assert read_num_params({"num_params": 5_000_000}, readme) == 5_000_000


@pytest.mark.parametrize("meta", [None, {}, {"num_params": "many"}, {"num_params": 0}])
def test_num_params_falls_back_to_readme(meta):
    assert read_num_params(meta, "- Total parameters: `5,766,548`") == 5766548


def test_num_params_unknown():
    assert read_num_params(None, None) is None
    row = metrics_to_row(RAWNET3, {"m.EER": {"vox1_o": {"EER": 0.7}}})
    assert row["params"] == ""
