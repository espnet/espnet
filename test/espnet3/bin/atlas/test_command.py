"""Tests for ``espnet3.bin.atlas.command``: init, stop, status, run and tick jobs."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas import command
from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.config import load_atlas_config
from espnet3.bin.atlas.core.models import Resources
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.main import main
from test.espnet3.bin.atlas._helpers import STUDY, _job, _trial


def _write_config(study_dir, controller=None):
    """Write a minimal frozen ``atlas.yaml`` into ``study_dir``."""
    cfg = {
        "atlas": {
            "study_name": STUDY,
            "metric": {"name": "wer", "mode": "min"},
            "submission": {"controller": controller or {}},
            "tick_interval_sec_idle": 3,
            "tick_interval_sec_trial_active": 7,
        }
    }
    study_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), study_dir / "atlas.yaml")


class _FakeRuntime:
    """Minimal runtime double for the controller loop and tick submission."""

    def __init__(self, study_dir, stop_after=None, done_after=None):
        self.study_dir = self.recipe_dir = study_dir
        self.study_id = STUDY
        self.logger = logging.getLogger("test")
        self.config = OmegaConf.load(study_dir / "atlas.yaml")
        self.state = StateStore(study_dir)
        self.state.create_or_load_study(STUDY, study_dir)
        self.ticks = 0
        self.stop_after, self.done_after = stop_after, done_after
        self.submitted, self.reconciled = [], []
        self.fail_submit = False

    def tick(self):
        self.ticks += 1
        if self.stop_after and self.ticks >= self.stop_after:
            (self.study_dir / "STOP").write_text("x")

    def should_stop(self):
        return bool(self.done_after and self.ticks >= self.done_after)

    def reconcile_tick_jobs(self, exclude_job_id=None):
        self.reconciled.append(exclude_job_id)

    def submit_job(self, **kwargs):
        if self.fail_submit:
            raise RuntimeError("qsub down")
        self.submitted.append(kwargs)
        job = _job(kwargs["job_id"], job_type="tick", backend="pbs")
        self.state.create_job(job)
        return job


@pytest.fixture
def no_sleep(monkeypatch):
    """Replace ``asyncio.sleep`` with a recorder."""
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(command.asyncio, "sleep", fake_sleep)
    return sleeps


def _worker(runtime, job_id=None, handoff_after=None, started=0.0, poll=None):
    """Run the controller worker to completion."""
    asyncio.run(
        command._run_controller_worker(
            runtime, job_id, Resources(), handoff_after, started, poll
        )
    )


# --------------------------------------------------------------------- stop/status


def test_handle_stop_writes_file_and_marks_study_stopped(tmp_path):
    _write_config(tmp_path)
    StateStore(tmp_path).create_or_load_study(STUDY, tmp_path)
    assert command.handle_stop(argparse.Namespace(study_dir=str(tmp_path))) == 0
    assert (tmp_path / "STOP").read_text() == "stop\n"
    assert StateStore(tmp_path).get_study(STUDY).status == "stopped"


def test_handle_stop_refuses_a_directory_that_is_not_a_study(tmp_path, capsys):
    """A directory without ``atlas.yaml`` gets no STOP file and a non-zero exit."""
    with pytest.raises(AtlasError, match="not an Atlas study"):
        command.handle_stop(argparse.Namespace(study_dir=str(tmp_path)))
    assert not (tmp_path / "STOP").exists()
    assert main(["atlas", "stop", "--study-dir", str(tmp_path)]) == 1
    assert "not an Atlas study" in capsys.readouterr().err


def test_handle_status_prints_trials_best_and_jobs(tmp_path, capsys):
    _write_config(tmp_path)
    state = StateStore(tmp_path)
    state.create_or_load_study(STUDY, tmp_path)
    state.create_trial(_trial("trial_000001", score=0.2, status="accepted"))
    state.create_trial(_trial("trial_000002", status="running"))
    state.create_job(_job("j1", trial_id="trial_000002"))
    state.create_job(_job("j2", job_type="tick"))
    (tmp_path / "STOP").write_text("x")

    command.handle_status(argparse.Namespace(study_dir=str(tmp_path)))

    out = capsys.readouterr().out
    for line in (
        "trials: 2",
        "best: trial_000001 score=0.2",
        "trial_status: accepted=1 running=1",
        "stop_file: yes",
        "active_jobs: 2",
        "trial_000002 trial running id=ext_j1",
        "  - tick running id=ext_j2",
    ):
        assert line in out


def test_handle_status_without_trials(tmp_path, capsys):
    _write_config(tmp_path)
    StateStore(tmp_path).create_or_load_study(STUDY, tmp_path)
    command.handle_status(argparse.Namespace(study_dir=str(tmp_path)))
    out = capsys.readouterr().out
    assert "trials: 0" in out and "best:" not in out and "stop_file: no" in out


# ---------------------------------------------------------------------- tick jobs


def test_ensure_tick_job_submits_when_none_active(tmp_path):
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path)
    job_id = command._ensure_tick_job(runtime, Resources(cpus=2), exclude_job_id="me")
    assert job_id.startswith("ar_tick_") and runtime.reconciled == ["me"]
    (submitted,) = runtime.submitted
    assert submitted["job_type"] == "tick"
    assert submitted["command"][-2:] == ["--job-id", job_id]
    assert "PYTHONPATH" in submitted["env"]
    (job_yaml,) = (tmp_path / "ticks").glob("tick_*/job.yaml")
    assert OmegaConf.load(job_yaml).backend == "pbs"


def test_ensure_tick_job_reuses_active_tick_and_honours_stop(tmp_path):
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path)
    runtime.state.create_job(_job("live", job_type="tick"))
    assert command._ensure_tick_job(runtime, Resources()) == "live"
    assert runtime.submitted == []
    assert command._ensure_tick_job(runtime, Resources(), exclude_job_id="live")
    assert len(runtime.submitted) == 1
    (tmp_path / "STOP").write_text("x")
    assert command._ensure_tick_job(runtime, Resources()) is None
    assert len(runtime.submitted) == 1


def test_register_tick_job_records_failed_submission(tmp_path):
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path)
    runtime.fail_submit = True
    with pytest.raises(RuntimeError, match="qsub down"):
        command._register_tick_job(runtime, Resources())
    (error,) = (tmp_path / "ticks").glob("tick_*/submission_error.txt")
    assert "RuntimeError: qsub down" in error.read_text()
    assert "tick_job_submission_failed" in (tmp_path / "state_events.csv").read_text()


# ------------------------------------------------------------------ controller loop


def test_controller_worker_returns_immediately_on_stop_file(tmp_path, no_sleep):
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path)
    (tmp_path / "STOP").write_text("x")
    _worker(runtime)
    assert runtime.ticks == 0 and no_sleep == []


@pytest.mark.parametrize(
    "running_trial,poll,expected_sleeps",
    [(True, None, [7, 7]), (False, None, [3, 3]), (False, 0.2, [1, 1])],
)
def test_controller_worker_sleeps_by_interval_until_stop(
    tmp_path, no_sleep, running_trial, poll, expected_sleeps
):
    """The sleep is the active or idle interval, or the poll interval, min 1s."""
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path, stop_after=3)
    if running_trial:
        runtime.state.create_trial(_trial(status="running"))
    _worker(runtime, poll=poll)
    assert runtime.ticks == 3 and no_sleep == expected_sleeps


def test_controller_worker_waits_for_outstanding_work_when_done(tmp_path, no_sleep):
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path, done_after=1, stop_after=4)
    runtime.state.create_job(_job("trial_job"))
    runtime.state.create_node_run("r1", STUDY, "n")
    _worker(runtime)
    assert runtime.ticks == 4

    no_sleep.clear()
    fresh = tmp_path / "fresh"
    _write_config(fresh)
    runtime = _FakeRuntime(fresh, done_after=1)
    _worker(runtime, job_id="me")
    assert runtime.ticks == 1 and no_sleep == []


@pytest.mark.parametrize("tick_is_slow", [False, True])
def test_controller_worker_hands_off_at_the_deadline(
    tmp_path, no_sleep, monkeypatch, tick_is_slow
):
    """Past ``handoff_after`` the worker submits a successor instead of ticking."""
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path)
    handoffs = []
    monkeypatch.setattr(
        command,
        "_ensure_tick_job",
        lambda rt, res, exclude_job_id=None: handoffs.append(exclude_job_id),
    )
    now = [1000.0 if not tick_is_slow else 0.0]
    monkeypatch.setattr(command.time, "monotonic", lambda: now[0])
    if tick_is_slow:
        original = runtime.tick

        def slow_tick():
            original()
            now[0] = 1000.0

        runtime.tick = slow_tick
    _worker(runtime, job_id="me", handoff_after=10)
    assert runtime.ticks == int(tick_is_slow) and handoffs == ["me"] and no_sleep == []


def test_controller_sleep_is_capped_to_remaining_handoff_time(tmp_path, monkeypatch):
    """The sleep never overshoots the handoff deadline, then hands off."""
    _write_config(tmp_path)
    runtime = _FakeRuntime(tmp_path)
    handoffs, sleeps, now = [], [], [0.0]

    async def advancing_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(command.asyncio, "sleep", advancing_sleep)
    monkeypatch.setattr(command.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        command,
        "_ensure_tick_job",
        lambda rt, res, exclude_job_id=None: handoffs.append(exclude_job_id),
    )
    _worker(runtime, job_id="me", handoff_after=2.0, poll=600)
    assert (runtime.ticks, sleeps, handoffs) == (1, [2.0], ["me"])


def test_handle_run_queue_mode_submits_tick_job_and_returns(tmp_path, monkeypatch):
    _write_config(tmp_path, {"run_in": "queue", "resources": {"cpus": 2}})
    runtime = _FakeRuntime(tmp_path)
    monkeypatch.setattr(command, "_load_runtime", lambda *_: runtime)
    seen = []
    monkeypatch.setattr(
        command, "_ensure_tick_job", lambda rt, res: seen.append(res.cpus)
    )
    args = argparse.Namespace(
        study_dir=str(tmp_path), recipe_dir=str(tmp_path), poll_interval=None
    )
    assert command.handle_run(args) == 0
    assert seen == [2] and runtime.ticks == 0


def test_handle_run_local_loops_and_records_tick_job_status(
    tmp_path, monkeypatch, no_sleep
):
    """The in-process loop runs to completion; a tick job's status is recorded."""
    _write_config(tmp_path, {"handoff_after_sec": 0})
    runtime = _FakeRuntime(tmp_path, done_after=2)
    monkeypatch.setattr(command, "_load_runtime", lambda *_: runtime)
    args = argparse.Namespace(
        study_dir=str(tmp_path), recipe_dir=str(tmp_path), poll_interval=1.0
    )
    assert command.handle_run(args) == 0 and runtime.ticks == 2

    runtime.state.create_job(_job("tick_1", job_type="tick"))
    args.job_id = "tick_1"
    runtime.done_after, runtime.ticks = 1, 0
    command.handle_run(args)
    assert runtime.state.list_jobs(STUDY)[0].status == "completed"

    runtime.state.update_job_status("tick_1", "running")
    runtime.tick = lambda: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError):
        command.handle_run(args)
    assert runtime.state.list_jobs(STUDY)[0].status == "failed"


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
        "  agent: {provider: codex}",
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
        "atlas:\n  study_name: s\n  metric: {name: wer, mode: maximize}\n"
        "  submission: {resources: {}}\n"
    )
    with pytest.raises(ValueError, match="metric.mode"):
        load_atlas_config(config)


def test_handle_init_rejects_unknown_application(tmp_path):
    recipe, args = _init_args(tmp_path, "nope")
    (recipe / "graph.yaml").unlink()
    with pytest.raises(ValueError, match="atlas.application must name"):
        command.handle_init(args)


def test_handle_init_copies_objective_and_is_idempotent(tmp_path, monkeypatch):
    recipe, args = _init_args(tmp_path, "graph.yaml", objective="goal.md")
    monkeypatch.setattr(command, "_build_agent", lambda *_: object())
    assert command.handle_init(args) == 0
    study = recipe / "exp" / "atlas" / "s1"
    assert (study / "program.md").read_text() == "my goal"
    assert [r["node_name"] for r in StateStore(study).list_node_runs("s1")] == ["a"]
    command.handle_init(args)
    assert len(StateStore(study).list_node_runs("s1")) == 1


def test_handle_init_refuses_a_study_dir_that_holds_another_study(
    tmp_path, monkeypatch
):
    """Two studies must not share ``state_trials.csv`` (keyed by trial id only)."""
    monkeypatch.setattr(command, "_build_agent", lambda *_: object())
    _, first = _init_args(tmp_path, "graph.yaml", study_name="s1")
    _, second = _init_args(tmp_path, "graph.yaml", study_name="s2")
    assert command.handle_init(first) == 0
    with pytest.raises(AtlasError, match="already holds study 's1'"):
        command.handle_init(second)


@pytest.mark.parametrize(
    "application", ["hyperparameter_search", "architecture_search"]
)
def test_handle_init_uses_packaged_graph_and_template_program(
    tmp_path, monkeypatch, application
):
    """Every packaged graph initializes without a recipe-local graph file."""
    recipe, args = _init_args(tmp_path, application)
    (recipe / "graph.yaml").unlink()
    monkeypatch.setattr(command, "_build_agent", lambda *_: object())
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
    assert (
        parser.parse_args(["atlas", "stop", "--study-dir", "s"]).func
        is command.handle_stop
    )
    assert (
        parser.parse_args(["atlas", "status", "--study-dir", "s"]).func
        is command.handle_status
    )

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
    agent = command._build_agent(
        OmegaConf.create({"atlas": {"agent": {"provider": "claude"}}}), tmp_path
    )
    assert type(agent).__name__ == "CliAgent"
