"""Tests for ``espnet3.bin.atlas.command`` (init, status, and stop)."""

from __future__ import annotations

import argparse
import logging

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas import command
from espnet3.bin.atlas.core.models import JobRecord, Trial
from espnet3.bin.atlas.core.state import StateStore

STUDY = "study"


class _DummyStage:
    """Minimal importable stage target used by graph-loading tests."""


def _write_config(study_dir, extra=None):
    cfg = {
        "atlas": {
            "study_name": STUDY,
            "metric": {"name": "wer", "mode": "min"},
            "submission": {"controller": {}},
            "tick_interval_sec_idle": 3,
            "tick_interval_sec_trial_active": 7,
        }
    }
    if extra:
        cfg["atlas"]["submission"]["controller"].update(extra)
    study_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), study_dir / "atlas.yaml")


def _trial(trial_id, status, score=None):
    return Trial(
        trial_id=trial_id,
        study_id=STUDY,
        status=status,
        config_patch={},
        resolved_config_path=None,
        rationale="",
        expected_effect="",
        risk="",
        score=score,
        score_name="wer",
        decision=None,
        parent_trial_id=None,
        attempt_count=0,
        created_at="2020-01-01T00:00:00+00:00",
        updated_at="2020-01-01T00:00:00+00:00",
    )


def _job(job_id, job_type="tick", status="running", trial_id=None):
    return JobRecord(
        job_id=job_id,
        study_id=STUDY,
        trial_id=trial_id,
        node_run_id=None,
        backend="pbs",
        external_id=f"ext_{job_id}",
        status=status,
        command_json="{}",
        resources_json=None,
        workdir=None,
        stdout_path=None,
        stderr_path=None,
        job_type=job_type,
        created_at="2020-01-01T00:00:00+00:00",
        updated_at="2020-01-01T00:00:00+00:00",
    )


def test_handle_stop_writes_file_and_marks_study_stopped(tmp_path):
    """Write STOP and set the study status."""
    _write_config(tmp_path)
    StateStore(tmp_path).create_or_load_study(STUDY, tmp_path)

    assert command.handle_stop(argparse.Namespace(study_dir=str(tmp_path))) == 0

    assert (tmp_path / "STOP").read_text() == "stop\n"
    assert StateStore(tmp_path).get_study(STUDY).status == "stopped"


def test_handle_stop_tolerates_uninitialized_study(tmp_path):
    """Still write STOP when atlas.yaml is missing."""
    assert command.handle_stop(argparse.Namespace(study_dir=str(tmp_path))) == 0
    assert (tmp_path / "STOP").is_file()


def test_handle_status_prints_trials_best_and_jobs(tmp_path, capsys):
    """Summarize trials, best score, stop file and active jobs."""
    _write_config(tmp_path)
    state = StateStore(tmp_path)
    state.create_or_load_study(STUDY, tmp_path)
    state.create_trial(_trial("trial_000001", "accepted", 0.2))
    state.create_trial(_trial("trial_000002", "running"))
    state.create_job(_job("j1", job_type="trial", trial_id="trial_000002"))
    state.create_job(_job("j2"))
    (tmp_path / "STOP").write_text("x")

    command.handle_status(argparse.Namespace(study_dir=str(tmp_path)))

    out = capsys.readouterr().out
    assert "trials: 2" in out
    assert "best: trial_000001 score=0.2" in out
    assert "trial_status: accepted=1 running=1" in out
    assert "stop_file: yes" in out and "active_jobs: 2" in out
    assert "trial_000002 trial running id=ext_j1" in out
    assert "  - tick running id=ext_j2" in out


def test_handle_status_without_trials(tmp_path, capsys):
    """Print only the stable lines for an empty study."""
    _write_config(tmp_path)
    StateStore(tmp_path).create_or_load_study(STUDY, tmp_path)

    command.handle_status(argparse.Namespace(study_dir=str(tmp_path)))

    out = capsys.readouterr().out
    assert "trials: 0" in out and "best:" not in out and "stop_file: no" in out


def test_configure_logging_sets_atlas_logger_to_info():
    """Raise only the Atlas logger to INFO."""
    command._configure_logging()
    assert logging.getLogger("espnet3.bin.atlas").level == logging.INFO


def test_resolve_study_dir_handles_relative_and_absolute(tmp_path):
    """Resolve relative paths against the recipe directory."""
    assert command._resolve_study_dir(tmp_path, "exp/s") == (tmp_path / "exp/s")
    assert command._resolve_study_dir(tmp_path, tmp_path / "abs") == tmp_path / "abs"


def _init_args(tmp_path, application, objective=None):
    recipe = tmp_path / "recipe"
    (recipe / "conf").mkdir(parents=True)
    graph = recipe / "graph.yaml"
    graph.write_text(
        "name: g\nversion: 1\nstart: a\nnodes:\n  a:\n"
        f"    target: {__name__}._DummyStage\n"
        "    execution: local\n    terminal: true\n",
        encoding="utf-8",
    )
    lines = [
        "atlas:",
        "  study_name: s1",
        "  study_dir: exp/atlas/s1",
        f"  application: {application}",
        "  metric: {name: wer, mode: min}",
        "  submission: {resources: {}}",
        "  agent: {provider: codex}",
    ]
    if objective:
        lines.append(f"  objective_file: {objective}")
        (recipe / "conf" / objective).write_text("my goal", encoding="utf-8")
    config = recipe / "conf" / "atlas.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return recipe, argparse.Namespace(recipe_dir=str(recipe), config=str(config))


def test_handle_init_rejects_unknown_application(tmp_path):
    """List packaged graphs when the application cannot be found."""
    recipe, args = _init_args(tmp_path, "nope")
    (recipe / "graph.yaml").unlink()

    with pytest.raises(ValueError, match="atlas.application must name"):
        command.handle_init(args)


def test_handle_init_copies_objective_and_is_idempotent(tmp_path):
    """Create study files once and keep node runs on a second init."""
    recipe, args = _init_args(tmp_path, "graph.yaml", objective="goal.md")

    assert command.handle_init(args) == 0
    study = recipe / "exp" / "atlas" / "s1"
    assert (study / "program.md").read_text() == "my goal"
    runs = StateStore(study).list_node_runs("s1")
    assert [r["node_name"] for r in runs] == ["a"]

    command.handle_init(args)
    assert len(StateStore(study).list_node_runs("s1")) == 1


def test_handle_init_writes_template_program_when_missing(tmp_path):
    """Fall back to a template objective when objective_file is absent."""
    recipe, args = _init_args(tmp_path, "graph.yaml")

    assert command.handle_init(args) == 0

    study = recipe / "exp" / "atlas" / "s1"
    assert "Atlas Objective" in (study / "program.md").read_text()


def test_add_arguments_registers_atlas_subcommands():
    """Parse each atlas subcommand to its handler."""
    parser = argparse.ArgumentParser()
    command.add_arguments(parser.add_subparsers())

    init = parser.parse_args(
        ["atlas", "init", "--recipe-dir", "r", "--config", "c.yaml"]
    )
    assert init.func is command.handle_init
    stop = parser.parse_args(["atlas", "stop", "--study-dir", "s"])
    assert stop.func is command.handle_stop
    status = parser.parse_args(["atlas", "status", "--study-dir", "s"])
    assert status.func is command.handle_status


def test_atlas_cli_reports_user_errors_without_traceback(monkeypatch, capsys):
    """User-correctable Atlas errors are reported by the main CLI."""
    from espnet3.bin.atlas.core import AtlasError
    from espnet3.bin.main import main

    def fail(_args):
        raise AtlasError("invalid atlas setting")

    monkeypatch.setattr(command, "handle_status", fail)
    assert main(["atlas", "status", "--study-dir", "study"]) == 1
    error = capsys.readouterr().err
    assert "invalid atlas setting" in error
    assert "Traceback" not in error


def test_init_rejects_incompatible_graph_without_overwriting(tmp_path):
    """An existing pending run retains its graph when a refresh removes its node."""
    from espnet3.bin.atlas.core import AtlasError

    recipe, args = _init_args(tmp_path, "graph.yaml")
    assert command.handle_init(args) == 0
    study = recipe / "exp" / "atlas" / "s1"
    existing = (study / "graph.yaml").read_text()
    source = recipe / "graph.yaml"
    source.write_text(existing.replace("start: a", "start: b").replace("  a:", "  b:"))
    with pytest.raises(AtlasError, match="missing pending nodes: a"):
        command.handle_init(args)
    assert (study / "graph.yaml").read_text() == existing


def test_concurrent_init_creates_one_bootstrap_run(tmp_path):
    """Concurrent initializations cannot enqueue the bootstrap node twice."""
    from concurrent.futures import ThreadPoolExecutor

    recipe, args = _init_args(tmp_path, "graph.yaml")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(command.handle_init, [args, args])) == [0, 0]
    study = recipe / "exp" / "atlas" / "s1"
    assert len(StateStore(study).list_node_runs("s1")) == 1
