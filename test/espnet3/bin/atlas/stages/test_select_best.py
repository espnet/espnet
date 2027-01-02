"""Tests for espnet3.bin.atlas.stages.select_best."""

from __future__ import annotations

import csv
from pathlib import Path

from espnet3.bin.atlas.stages.select_best import SelectBestStage
from test.espnet3.bin.atlas._helpers import _context, _trial, load_yaml


def test_select_best_writes_sorted_leaderboard_and_best_files(tmp_path):
    config_file = tmp_path / "best.yaml"
    config_file.write_text("a: 1\n", encoding="utf-8")
    context = _context(tmp_path, trial=_trial("trial_000001", score=0.5))
    context.state.create_trial(
        _trial(
            "trial_000002",
            score=0.2,
            config_patch={"lr": 0.1},
            resolved_config_path=config_file,
            decision="accepted",
        )
    )
    context.state.create_trial(_trial("trial_000003"))

    result = SelectBestStage().run(context)

    assert result.status == "success"
    with open(result.artifacts["leaderboard"], encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["rank"], r["trial_id"]) for r in rows] == [
        ("1", "trial_000002"),
        ("2", "trial_000001"),
    ]
    assert rows[0]["decision"] == "accepted" and rows[1]["decision"] == ""
    best = load_yaml(context.study_dir / "best_trial.yaml")
    assert best["trial_id"] == "trial_000002"
    assert best["config_patch"] == {"lr": 0.1}
    assert (context.study_dir / "best_config.yaml").read_text() == "a: 1\n"


def test_select_best_sorts_descending_for_max_mode(tmp_path):
    context = _context(
        tmp_path,
        trial=_trial("trial_000001", score=0.5, score_name="acc"),
        atlas={"metric": {"name": "acc", "mode": "max"}},
    )
    context.state.create_trial(_trial("trial_000002", score=0.9, score_name="acc"))

    result = SelectBestStage().run(context)

    with open(result.artifacts["leaderboard"], encoding="utf-8", newline="") as fh:
        ids = [r["trial_id"] for r in csv.DictReader(fh)]
    assert ids == ["trial_000002", "trial_000001"]
    assert not (context.study_dir / "best_config.yaml").exists()


def test_select_best_without_scores_writes_only_a_header(tmp_path):
    context = _context(tmp_path, trial=_trial())

    result = SelectBestStage().run(context)

    lines = Path(result.artifacts["leaderboard"]).read_text().splitlines()
    assert lines == ["rank,trial_id,score,score_name,status,decision"]
    assert not (context.study_dir / "best_trial.yaml").exists()


def test_select_best_removes_stale_best_config_when_replacement_missing(tmp_path):
    """A new best trial without a resolved config removes ``best_config.yaml``."""
    cfg_a = tmp_path / "trial_a.yaml"
    cfg_a.write_text("lr: 0.01\n", encoding="utf-8")
    context = _context(
        tmp_path,
        trial=_trial(
            "trial_a", score=0.20, status="completed", resolved_config_path=cfg_a
        ),
    )
    SelectBestStage().run(context)
    assert (context.study_dir / "best_config.yaml").read_text() == "lr: 0.01\n"
    context.state.create_trial(_trial("trial_b", score=0.10, status="completed"))
    SelectBestStage().run(context)
    assert not (context.study_dir / "best_config.yaml").exists()
