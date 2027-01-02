"""Tests for espnet3.bin.atlas.stages.accept_or_reject."""

from __future__ import annotations

from pathlib import Path

import pytest

from espnet3.bin.atlas.stages.accept_or_reject import AcceptOrRejectStage
from test.espnet3.bin.atlas._helpers import STUDY, _context, _trial


def _decide(tmp_path, mode, old_score, new_score):
    """Run accept_or_reject for a new trial against an existing scored one."""
    context = _context(
        tmp_path,
        trial=_trial("trial_000002", score=new_score, status="completed"),
        atlas={"metric": {"name": "wer", "mode": mode}},
    )
    context.state.create_trial(_trial("trial_000001", score=old_score))
    return context, AcceptOrRejectStage().run(context)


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
    context, result = _decide(tmp_path, mode, old, new)

    assert result.status == expected
    trial = context.state.get_trial("trial_000002")
    assert (trial.status, trial.decision) == (expected, expected)
    text = Path(result.artifacts["decision"]).read_text(encoding="utf-8")
    assert f"# Decision: {expected}" in text
    if expected == "accepted":
        best = context.state.get_study(STUDY).current_best_trial_id
        assert best == "trial_000002"
    assert f"best_before: {old}" in text


def test_accept_or_reject_accepts_the_first_scored_trial(tmp_path):
    context = _context(
        tmp_path,
        trial=_trial(score=0.9, status="completed"),
        atlas={"metric": {"name": "wer", "mode": "min"}},
    )

    result = AcceptOrRejectStage().run(context)

    assert result.status == "accepted"
    assert "best_before: n/a" in Path(result.artifacts["decision"]).read_text(
        encoding="utf-8"
    )


def test_accept_or_reject_accepts_when_no_trial_has_the_metric(tmp_path):
    context = _context(
        tmp_path,
        trial=_trial(score=0.9, score_name="cer", status="completed"),
        atlas={"metric": {"name": "wer", "mode": "min"}},
    )
    assert AcceptOrRejectStage().run(context).status == "accepted"
