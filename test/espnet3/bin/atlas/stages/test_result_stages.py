"""Tests for collect_result, accept_or_reject, select_best and check_budget."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.stages.accept_or_reject import AcceptOrRejectStage
from espnet3.bin.atlas.stages.check_budget import CheckBudgetStage
from espnet3.bin.atlas.stages.collect_result import (
    CollectResultStage,
    _extract_from_json,
    _extract_from_pattern,
    _extract_metrics,
    _resolve_primary_score,
)
from espnet3.bin.atlas.stages.select_best import SelectBestStage
from test.espnet3.bin.atlas._helpers import (
    STUDY,
    FakeScheduler,
    make_context,
    make_trial,
)

# --------------------------------------------------------------- collect_result


def test_extract_from_json_resolves_literal_dotted_and_nested_keys(tmp_path):
    path = tmp_path / "r.json"
    data = {"a.b": 1, "x": {"y": {"z": 2}}, "dev-clean.WER": {"k": 3}}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _extract_from_json(path, "a.b") == 1
    assert _extract_from_json(path, "x.y.z") == 2
    assert _extract_from_json(path, "dev-clean.WER.k") == 3
    for missing in ("nope", "x.nope", "x.y.z.deeper"):
        with pytest.raises(AtlasError, match="Missing JSON key"):
            _extract_from_json(path, missing)


def test_extract_from_pattern_returns_the_first_number_in_any_notation(tmp_path):
    path = tmp_path / "log.txt"
    path.write_text("noise\nWER: 12.5 %\nWER: 9\nloss: 1e-05\nother: -2.5E+02\n")
    assert _extract_from_pattern(path, "WER: {value} %") == 12.5
    assert _extract_from_pattern(path, "loss: {value}") == pytest.approx(1e-5)
    assert _extract_from_pattern(path, "other: {value}") == pytest.approx(-250.0)
    with pytest.raises(AtlasError, match="not found"):
        _extract_from_pattern(path, "CER={value}")


def test_extract_metrics_handles_json_mean_pattern_and_missing_files(tmp_path):
    (tmp_path / "results").mkdir()
    scores = {
        "wer": 0.3,
        "sets": {"a": {"WER": 10, "CER": 1}, "b": {"WER": 20}, "c": 5},
    }
    (tmp_path / "results" / "scores.json").write_text(
        json.dumps(scores), encoding="utf-8"
    )
    (tmp_path / "results" / "out.log").write_text("final loss=0.75\n", encoding="utf-8")
    rules = [
        {"path": "results/scores.json", "key": "wer", "name": "wer"},
        {"path": "results/*.json", "key": "sets", "aggregate": "mean", "name": "mean"},
        {
            "path": "results/*.json",
            "key": "sets",
            "aggregate": "mean",
            "sub_key": "CER",
            "name": "cer",
        },
        {"path": "results/scores.json", "key": "wer"},
        {"path": "results/out.log", "pattern": "loss={value}"},
        {"path": "results/out.log", "name": "ignored"},
        {"path": "missing/*.json", "key": "wer", "name": "absent"},
        OmegaConf.create({"path": "results/scores.json", "name": "v", "key": "wer"}),
    ]
    metrics = _extract_metrics(tmp_path, rules)
    assert metrics == {"wer": 0.3, "mean": 15.0, "cer": 1.0, "out": 0.75, "v": 0.3}
    assert _extract_metrics(tmp_path, None) == {}


def test_extract_metrics_rejects_bad_mean_aggregation(tmp_path):
    (tmp_path / "s.json").write_text('{"v": 4, "d": {"a": {"x": 1}}}', encoding="utf-8")
    scalar = [{"path": "s.json", "key": "v", "aggregate": "mean", "name": "v"}]
    with pytest.raises(AtlasError, match="requires a dict"):
        _extract_metrics(tmp_path, scalar)
    empty = [{"path": "s.json", "key": "d", "aggregate": "mean", "name": "d"}]
    with pytest.raises(AtlasError, match="No 'WER' sub-values"):
        _extract_metrics(tmp_path, empty)


def test_resolve_primary_score_requires_a_finite_named_metric():
    assert _resolve_primary_score({"wer": "0.5"}, "wer") == 0.5
    with pytest.raises(AtlasError, match="was not extracted"):
        _resolve_primary_score({}, "wer")
    for bad in ("nan", float("inf")):
        with pytest.raises(AtlasError, match="must be finite"):
            _resolve_primary_score({"wer": bad}, "wer")


def _collect_context(tmp_path, trial, rules):
    atlas = {"metric": {"name": "wer", "mode": "min", "extraction": rules}}
    return make_context(tmp_path, trial=trial, atlas=atlas)


def test_collect_result_stores_score_and_keeps_an_accepted_status(tmp_path):
    rules = [{"path": "m.json", "key": "wer", "name": "wer"}]
    context = _collect_context(tmp_path, make_trial(), rules)
    (context.get_trial_dir() / "m.json").write_text('{"wer": 0.2}', encoding="utf-8")

    result = CollectResultStage().run(context)

    assert result.status == "success" and result.payload == {"score": 0.2}
    stored = context.state.get_trial("trial_000001")
    assert (stored.score, stored.score_name, stored.status) == (0.2, "wer", "completed")
    assert stored.metrics == {"wer": 0.2}

    stored.status = "accepted"
    context.state.update_trial(stored)
    context.current_trial = stored
    CollectResultStage().run(context)
    assert context.state.get_trial("trial_000001").status == "accepted"


def test_collect_result_fails_the_trial_when_the_score_is_missing(tmp_path):
    context = _collect_context(tmp_path, make_trial(), [])
    result = CollectResultStage().run(context)
    assert result.status == "failure" and "was not extracted" in result.message
    assert context.state.get_trial("trial_000001").status == "failed"


# ------------------------------------------------------------- accept_or_reject


@pytest.mark.parametrize(
    "mode,old,new,expected",
    [
        ("min", 0.5, 0.3, "accepted"),
        ("min", 0.5, 0.7, "rejected"),
        ("max", 0.5, 0.7, "accepted"),
        ("max", 0.5, 0.3, "rejected"),
    ],
)
def test_accept_or_reject_compares_scores_by_metric_mode(
    tmp_path, mode, old, new, expected
):
    context = make_context(
        tmp_path,
        trial=make_trial("trial_000002", score=new, status="completed"),
        atlas={"metric": {"name": "wer", "mode": mode}},
    )
    context.state.create_trial(make_trial("trial_000001", score=old))

    result = AcceptOrRejectStage().run(context)

    assert result.status == expected
    trial = context.state.get_trial("trial_000002")
    assert (trial.status, trial.decision) == (expected, expected)
    text = Path(result.artifacts["decision"]).read_text(encoding="utf-8")
    assert f"# Decision: {expected}" in text and f"best_before: {old}" in text
    if expected == "accepted":
        assert context.state.get_study(STUDY).current_best_trial_id == "trial_000002"


@pytest.mark.parametrize("score_name", ["wer", "cer"])
def test_accept_or_reject_accepts_the_first_scored_trial(tmp_path, score_name):
    """The first trial is accepted, also when no trial has the study metric yet."""
    trial = make_trial(score=0.9, score_name=score_name, status="completed")
    context = make_context(tmp_path, trial=trial)
    result = AcceptOrRejectStage().run(context)
    assert result.status == "accepted"
    text = Path(result.artifacts["decision"]).read_text(encoding="utf-8")
    assert "best_before: n/a" in text


# ------------------------------------------------------------------ select_best


def _leaderboard_ids(result):
    with open(result.artifacts["leaderboard"], encoding="utf-8", newline="") as handle:
        return [
            (row["rank"], row["trial_id"], row["decision"])
            for row in csv.DictReader(handle)
        ]


def test_select_best_writes_sorted_leaderboard_and_best_files(tmp_path):
    config_file = tmp_path / "best.yaml"
    config_file.write_text("a: 1\n", encoding="utf-8")
    context = make_context(tmp_path, trial=make_trial("trial_000001", score=0.5))
    context.state.create_trial(
        make_trial(
            "trial_000002",
            score=0.2,
            config_patch={"lr": 0.1},
            resolved_config_path=config_file,
            decision="accepted",
        )
    )
    context.state.create_trial(make_trial("trial_000003"))

    result = SelectBestStage().run(context)

    assert result.status == "success"
    assert _leaderboard_ids(result) == [
        ("1", "trial_000002", "accepted"),
        ("2", "trial_000001", ""),
    ]
    best = OmegaConf.load(context.study_dir / "best_trial.yaml")
    assert best.trial_id == "trial_000002" and best.config_patch == {"lr": 0.1}
    assert (context.study_dir / "best_config.yaml").read_text() == "a: 1\n"

    # A new best trial without a resolved config removes ``best_config.yaml``.
    context.state.create_trial(
        make_trial("trial_000004", score=0.1, status="completed")
    )
    SelectBestStage().run(context)
    assert not (context.study_dir / "best_config.yaml").exists()


def test_select_best_sorts_descending_for_max_mode(tmp_path):
    context = make_context(
        tmp_path,
        trial=make_trial("trial_000001", score=0.5, score_name="acc"),
        atlas={"metric": {"name": "acc", "mode": "max"}},
    )
    context.state.create_trial(make_trial("trial_000002", score=0.9, score_name="acc"))
    result = SelectBestStage().run(context)
    assert [trial_id for _, trial_id, _ in _leaderboard_ids(result)] == [
        "trial_000002",
        "trial_000001",
    ]
    assert not (context.study_dir / "best_config.yaml").exists()


def test_select_best_without_scores_writes_only_a_header(tmp_path):
    context = make_context(tmp_path, trial=make_trial())
    result = SelectBestStage().run(context)
    lines = Path(result.artifacts["leaderboard"]).read_text().splitlines()
    assert lines == ["rank,trial_id,score,score_name,status,decision"]
    assert not (context.study_dir / "best_trial.yaml").exists()


# ----------------------------------------------------------------- check_budget


@pytest.mark.parametrize("spent, expected", [(False, "continue"), (True, "done")])
def test_check_budget_routes_done_only_when_the_budget_is_spent(spent, expected):
    context = SimpleNamespace(scheduler=FakeScheduler(stop=spent))
    assert CheckBudgetStage().run(context).status == expected
