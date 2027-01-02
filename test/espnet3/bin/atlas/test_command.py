"""Tests for ``espnet3.bin.atlas.command``: init, run, status and stop."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas import command
from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.config import load_atlas_config
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.main import main
from test.espnet3.bin.atlas._helpers import STUDY, make_job, make_trial


def _write_config(study_dir):
    """Write a minimal frozen ``atlas.yaml`` into ``study_dir``."""
    config = {
        "atlas": {
            "study_name": STUDY,
            "metric": {"name": "wer", "mode": "min"},
            "submission": {"controller": {}},
        }
    }
    study_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(config), study_dir / "atlas.yaml")


def _args(study_dir, **extra):
    """Build CLI arguments for the study/recipe directory ``study_dir``."""
    values = {"study_dir": str(study_dir), "recipe_dir": str(study_dir)}
    values.update({"poll_interval": None, **extra})
    return argparse.Namespace(**values)


def _no_agent(config, recipe_dir):
    """Stand-in for ``_build_agent`` when no agent is needed."""
    return object()


# --------------------------------------------------------------------- stop/status


def test_handle_stop_writes_file_and_marks_study_stopped(tmp_path):
    _write_config(tmp_path)
    StateStore(tmp_path).create_or_load_study(STUDY, tmp_path)
    assert command.handle_stop(_args(tmp_path)) == 0
    assert (tmp_path / "STOP").read_text() == "stop\n"
    assert StateStore(tmp_path).get_study(STUDY).status == "stopped"


def test_handle_stop_refuses_a_directory_that_is_not_a_study(tmp_path, capsys):
    """A directory without ``atlas.yaml`` gets no STOP file and a non-zero exit."""
    with pytest.raises(AtlasError, match="not an Atlas study"):
        command.handle_stop(_args(tmp_path))
    assert not (tmp_path / "STOP").exists()
    assert main(["atlas", "stop", "--study-dir", str(tmp_path)]) == 1
    assert "not an Atlas study" in capsys.readouterr().err


def test_handle_status_prints_trials_best_and_jobs(tmp_path, capsys):
    _write_config(tmp_path)
    state = StateStore(tmp_path)
    state.create_or_load_study(STUDY, tmp_path)
    command.handle_status(_args(tmp_path))
    output = capsys.readouterr().out
    assert "trials: 0" in output and "best:" not in output
    assert "stop_file: no" in output

    state.create_trial(make_trial("trial_000001", score=0.2, status="accepted"))
    state.create_trial(make_trial("trial_000002", status="running"))
    state.create_job(make_job("j1", trial_id="trial_000002"))
    state.create_job(make_job("j2", job_type="tick"))
    (tmp_path / "STOP").write_text("x")
    command.handle_status(_args(tmp_path))
    output = capsys.readouterr().out
    for line in (
        "trials: 2",
        "best: trial_000001 score=0.2",
        "trial_status: accepted=1 running=1",
        "stop_file: yes",
        "active_jobs: 2",
        "trial_000002 trial running id=ext_j1",
        "  - tick running id=ext_j2",
    ):
        assert line in output


# ----------------------------------------------------------------------------- run


class FakeRuntime:
    """Record how ``handle_run`` hands the study over to the runtime."""

    def __init__(self):
        self.calls = []

    def run(self, job_id=None, poll_interval=None):
        self.calls.append((job_id, poll_interval))
        return 0


def test_handle_run_hands_over_to_the_runtime(tmp_path, monkeypatch):
    """The command only loads the study and calls ``runtime.run``."""
    _write_config(tmp_path)
    runtime = FakeRuntime()

    def load_fake_runtime(study_dir, recipe_dir):
        assert (study_dir, recipe_dir) == (tmp_path, tmp_path)
        return runtime

    monkeypatch.setattr(command, "_load_runtime", load_fake_runtime)
    assert command.handle_run(_args(tmp_path, poll_interval=1.0)) == 0
    assert command.handle_run(_args(tmp_path, job_id="tick_1")) == 0
    assert runtime.calls == [(None, 1.0), ("tick_1", None)]


def test_handle_run_requires_an_initialized_study(tmp_path):
    with pytest.raises(AtlasError, match="not an Atlas study"):
        command.handle_run(_args(tmp_path))


# ---------------------------------------------------------------------------- init


def _init_args(tmp_path, application, objective=None, study_name="s1"):
    """Write a recipe with a one-node graph and return ``(recipe_dir, args)``."""
    recipe = tmp_path / "recipe"
    (recipe / "conf").mkdir(parents=True, exist_ok=True)
    (recipe / "graph.yaml").write_text(
        "name: g\nversion: 1\nstart: a\nnodes:\n  a:\n"
        "    target: espnet3.bin.atlas.stages.check_budget.CheckBudgetStage\n"
        "    execution: local\n    terminal: true\n",
        encoding="utf-8",
    )
    lines = [
        "atlas:",
        f"  study_name: {study_name}",
        "  study_dir: exp/atlas/s1",
        f"  application: {application}",
        "  metric: {name: wer, mode: min}",
        "  submission: {resources: {}}",
        "  agent: {backend: codex}",
    ]
    if objective:
        lines.append(f"  objective_file: {objective}")
        (recipe / "conf" / objective).write_text("my goal", encoding="utf-8")
    config = recipe / "conf" / f"atlas_{study_name}.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return recipe, argparse.Namespace(recipe_dir=str(recipe), config=str(config))


def test_load_atlas_config_rejects_modes_other_than_min_and_max(tmp_path):
    """``maximize`` is a typo, not a synonym of ``max``."""
    config = tmp_path / "atlas.yaml"
    config.write_text(
        "atlas:\n  study_name: s\n  study_dir: exp/s\n"
        "  metric: {name: wer, mode: maximize}\n  submission: {resources: {}}\n"
    )
    with pytest.raises(AtlasError, match="metric.mode"):
        load_atlas_config(config)


def test_handle_init_rejects_unknown_application(tmp_path):
    recipe, args = _init_args(tmp_path, "nope")
    (recipe / "graph.yaml").unlink()
    with pytest.raises(ValueError, match="atlas.application must name"):
        command.handle_init(args)


def test_handle_init_copies_objective_and_is_idempotent(tmp_path, monkeypatch):
    recipe, args = _init_args(tmp_path, "graph.yaml", objective="goal.md")
    monkeypatch.setattr(command, "_build_agent", _no_agent)
    assert command.handle_init(args) == 0
    study = recipe / "exp" / "atlas" / "s1"
    assert (study / "program.md").read_text() == "my goal"
    assert [row["node_name"] for row in StateStore(study).list_node_runs("s1")] == ["a"]
    command.handle_init(args)
    assert len(StateStore(study).list_node_runs("s1")) == 1


def test_handle_init_refuses_a_study_dir_that_holds_another_study(
    tmp_path, monkeypatch
):
    """Two studies must not share ``state_trials.csv`` (keyed by trial id only)."""
    monkeypatch.setattr(command, "_build_agent", _no_agent)
    _, first = _init_args(tmp_path, "graph.yaml", study_name="s1")
    _, second = _init_args(tmp_path, "graph.yaml", study_name="s2")
    assert command.handle_init(first) == 0
    with pytest.raises(AtlasError, match="already holds study 's1'"):
        command.handle_init(second)


def test_handle_init_uses_packaged_graph_and_template_program(tmp_path, monkeypatch):
    """The packaged graph initializes without a recipe-local graph file."""
    recipe, args = _init_args(tmp_path, "hyperparameter_search")
    (recipe / "graph.yaml").unlink()
    monkeypatch.setattr(command, "_build_agent", _no_agent)
    assert command.handle_init(args) == 0
    study = recipe / "exp" / "atlas" / "s1"
    assert "Atlas Objective" in (study / "program.md").read_text()
    graph = json.dumps(OmegaConf.to_container(OmegaConf.load(study / "graph.yaml")))
    assert "propose_trial" in graph
    (pending,) = StateStore(study).get_pending_node_runs("s1")
    assert pending["node_name"] == "research_context"


def test_init_rejects_incompatible_graph_without_overwriting(tmp_path):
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
    recipe, args = _init_args(tmp_path, "graph.yaml")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(command.handle_init, [args, args])) == [0, 0]
    assert len(StateStore(recipe / "exp" / "atlas" / "s1").list_node_runs("s1")) == 1


# ---------------------------------------------------------------------------- misc


def test_cli_plumbing(tmp_path, monkeypatch, capsys):
    """Subcommands parse to their handlers; AtlasError is reported without traceback."""
    parser = argparse.ArgumentParser()
    command.add_arguments(parser.add_subparsers())
    run = parser.parse_args(
        ["atlas", "run", "--study-dir", "s", "--recipe-dir", "r", "--job-id", "j"]
    )
    assert run.func is command.handle_run and run.job_id == "j"
    stop = parser.parse_args(["atlas", "stop", "--study-dir", "s"])
    assert stop.func is command.handle_stop
    status = parser.parse_args(["atlas", "status", "--study-dir", "s"])
    assert status.func is command.handle_status

    def fail(_args):
        raise AtlasError("invalid atlas setting")

    monkeypatch.setattr(command, "handle_status", fail)
    assert main(["atlas", "status", "--study-dir", "study"]) == 1
    error = capsys.readouterr().err
    assert "invalid atlas setting" in error and "Traceback" not in error

    command._configure_logging()
    assert logging.getLogger("espnet3.bin.atlas").level == logging.INFO
    assert command._resolve_study_dir(tmp_path, "exp/s") == tmp_path / "exp/s"
    assert command._resolve_study_dir(tmp_path, tmp_path / "abs") == tmp_path / "abs"
    agent_config = OmegaConf.create({"atlas": {"agent": {"backend": "claude"}}})
    assert type(command._build_agent(agent_config, tmp_path)).__name__ == "CliAgent"
