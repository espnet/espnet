"""Tests for the controller: the tick loop, tick jobs and the handoff."""

from __future__ import annotations

import pytest

from espnet3.bin.atlas.core import SubmissionFailedError
from espnet3.bin.atlas.core.scheduler.controller import Controller
from test.espnet3.bin.atlas._helpers import (
    STUDY,
    load_yaml,
    make_graph,
    make_job,
    make_node,
    make_runtime,
    make_trial,
)


class Clock:
    """A manual clock: ``sleep`` records requests; time moves only when told to."""

    def __init__(self, advance=False, readings=()):
        self.now = 0.0
        self.sleeps = []
        self.advance = advance
        self.readings = list(readings)

    def __call__(self):
        if self.readings:
            self.now = self.readings.pop(0)
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        if len(self.sleeps) > 50:
            raise AssertionError("the controller loop did not stop")
        if self.advance:
            self.now += seconds


def _controller(tmp_path, controller=None, clock=None, **atlas):
    """Build a runtime with tick intervals 7 (busy) / 3 (idle) and its controller."""
    runtime = make_runtime(
        tmp_path,
        make_graph(make_node("n", terminal=True)),
        tick_interval_sec_idle=3,
        tick_interval_sec_trial_active=7,
        submission={"controller": controller or {}},
        **atlas,
    )
    clock = clock or Clock()
    return runtime, Controller(runtime, sleep=clock.sleep, clock=clock), clock


def _scripted_ticks(runtime, stop_after=None, done_after=None):
    """Count ticks; write ``STOP`` at ``stop_after``; finish at ``done_after``."""
    counter = {"ticks": 0}

    def tick(trial_id=None):
        counter["ticks"] += 1
        if stop_after and counter["ticks"] >= stop_after:
            (runtime.study_dir / "STOP").write_text("x")

    def should_stop():
        return bool(done_after and counter["ticks"] >= done_after)

    runtime.tick = tick
    runtime.should_stop = should_stop
    return counter


def _accepting_submission(runtime):
    """Return a ``submit`` double that records a submitted ``pbs`` tick job."""
    submitted = []

    def submit(**kwargs):
        submitted.append(kwargs)
        job = make_job(kwargs["job_id"], job_type="tick", backend="pbs")
        runtime.state.create_job(job)
        return job

    runtime.jobs.submit = submit
    return submitted


# -------------------------------------------------------------------- intervals


@pytest.mark.parametrize(
    "running_trial, poll, expected",
    [(True, None, 7.0), (False, None, 3.0), (False, 0.2, 1.0), (True, 12, 12.0)],
)
def test_tick_interval_prefers_the_poll_then_the_busy_or_idle_setting(
    tmp_path, running_trial, poll, expected
):
    runtime, controller, _ = _controller(tmp_path)
    if running_trial:
        runtime.state.create_trial(make_trial(status="running"))
    assert controller.tick_interval(poll) == expected


def test_is_finished_waits_for_pending_runs_and_non_tick_jobs(tmp_path):
    runtime, controller, _ = _controller(tmp_path)
    runtime.should_stop = always_stop
    assert controller.is_finished() is True
    runtime.state.create_job(make_job("tick_1", job_type="tick"))
    assert controller.is_finished() is True
    runtime.state.create_job(make_job("trial_job"))
    assert controller.is_finished() is False
    runtime.state.update_job_status("trial_job", "completed")
    runtime.state.create_node_run("r1", STUDY, "n")
    assert controller.is_finished() is False


def always_stop():
    """A ``should_stop`` double that always asks to stop."""
    return True


# --------------------------------------------------------------------- the loop


def test_run_loop_returns_immediately_on_stop_file(tmp_path):
    runtime, controller, clock = _controller(tmp_path)
    counter = _scripted_ticks(runtime)
    (runtime.study_dir / "STOP").write_text("x")
    controller.run_loop(None, None)
    assert counter["ticks"] == 0 and clock.sleeps == []


@pytest.mark.parametrize(
    "running_trial, poll, expected_sleeps",
    [(True, None, [7, 7]), (False, None, [3, 3]), (False, 0.2, [1, 1])],
)
def test_run_loop_sleeps_by_interval_until_stop(
    tmp_path, running_trial, poll, expected_sleeps
):
    """The sleep is the busy or idle interval, or the poll interval, min 1s."""
    runtime, controller, clock = _controller(tmp_path)
    counter = _scripted_ticks(runtime, stop_after=3)
    if running_trial:
        runtime.state.create_trial(make_trial(status="running"))
    controller.run_loop(None, None, poll)
    assert counter["ticks"] == 3 and clock.sleeps == expected_sleeps


def test_run_loop_waits_for_outstanding_work_when_done(tmp_path):
    runtime, controller, clock = _controller(tmp_path)
    counter = _scripted_ticks(runtime, stop_after=4, done_after=1)
    runtime.state.create_job(make_job("trial_job"))
    runtime.state.create_node_run("r1", STUDY, "n")
    controller.run_loop(None, None)
    assert counter["ticks"] == 4

    runtime, controller, clock = _controller(tmp_path / "fresh")
    counter = _scripted_ticks(runtime, done_after=1)
    controller.run_loop("me", None)
    assert counter["ticks"] == 1 and clock.sleeps == []


@pytest.mark.parametrize("tick_is_slow", [False, True])
def test_run_loop_hands_off_at_the_deadline(tmp_path, tick_is_slow):
    """Past ``handoff_after`` the loop submits a successor instead of ticking."""
    # The loop reads the clock once at start, then before each deadline check.
    clock = Clock(readings=[0.0, 0.0] if tick_is_slow else [0.0, 1000.0])
    runtime, controller, clock = _controller(tmp_path, clock=clock)
    counter = _scripted_ticks(runtime)
    handoffs = []

    def record_handoff(exclude_job_id=None):
        handoffs.append(exclude_job_id)

    controller.ensure_tick_job = record_handoff
    if tick_is_slow:
        original = runtime.tick

        def slow_tick(trial_id=None):
            original()
            clock.now = 1000.0

        runtime.tick = slow_tick
    controller.run_loop("me", 10)
    assert counter["ticks"] == int(tick_is_slow)
    assert handoffs == ["me"] and clock.sleeps == []


def test_run_loop_caps_the_sleep_to_the_remaining_handoff_time(tmp_path):
    """The sleep never overshoots the handoff deadline, then hands off."""
    clock = Clock(advance=True)
    runtime, controller, clock = _controller(tmp_path, clock=clock)
    counter = _scripted_ticks(runtime)
    handoffs = []

    def record_handoff(exclude_job_id=None):
        handoffs.append(exclude_job_id)

    controller.ensure_tick_job = record_handoff
    controller.run_loop("me", 2.0, 600)
    assert (counter["ticks"], clock.sleeps, handoffs) == (1, [2.0], ["me"])


# -------------------------------------------------------------------- tick jobs


def test_ensure_tick_job_submits_reuses_and_honours_stop(tmp_path):
    runtime, controller, _ = _controller(tmp_path, {"resources": {"cpus": 2}})
    submitted = _accepting_submission(runtime)
    reconciled = []

    def record_reconcile(exclude_job_id=None):
        reconciled.append(exclude_job_id)

    runtime.jobs.reconcile_ticks = record_reconcile

    job_id = controller.ensure_tick_job(exclude_job_id="me")

    assert job_id.startswith("atlas_tick_") and reconciled == ["me"]
    (request,) = submitted
    assert (request["job_type"], request["name"]) == ("tick", "atlas-study-controller")
    assert request["command"][-2:] == ["--job-id", job_id]
    assert request["resources"].cpus == 2
    assert "PYTHONPATH" in request["env"]
    submission = load_yaml(runtime.study_dir / "ticks" / job_id / "submission.yaml")
    assert submission["backend"] == "pbs"

    assert controller.ensure_tick_job() == job_id
    assert len(submitted) == 1
    (runtime.study_dir / "STOP").write_text("x")
    assert controller.ensure_tick_job(exclude_job_id=job_id) is None
    assert len(submitted) == 1


def test_run_in_queue_mode_submits_the_tick_job_and_returns(tmp_path):
    runtime, controller, _ = _controller(tmp_path, {"run_in": "queue"})
    submitted = _accepting_submission(runtime)
    counter = _scripted_ticks(runtime)
    assert controller.run() == 0
    assert len(submitted) == 1 and counter["ticks"] == 0


def test_run_local_loops_and_records_the_tick_job_status(tmp_path):
    """The in-process loop runs to completion; a tick job's status is recorded."""
    runtime, controller, _ = _controller(tmp_path, {"handoff_after_sec": 0})
    counter = _scripted_ticks(runtime, done_after=2)
    assert controller.run(poll_interval=1.0) == 0 and counter["ticks"] == 2

    runtime.state.create_job(make_job("tick_1", job_type="tick"))
    counter = _scripted_ticks(runtime, done_after=1)
    controller.run(job_id="tick_1")
    assert runtime.state.list_jobs(STUDY)[0].status == "completed"

    def broken_tick(trial_id=None):
        raise ValueError("boom")

    runtime.state.update_job_status("tick_1", "running")
    runtime.tick = broken_tick
    with pytest.raises(ValueError):
        controller.run(job_id="tick_1")
    assert runtime.state.list_jobs(STUDY)[0].status == "failed"


def test_run_loop_survives_submission_failures_until_the_limit(tmp_path):
    """Failed submissions are retried next tick; the limit stops the study."""
    runtime, controller, clock = _controller(tmp_path)
    runtime.config.atlas.submission.max_consecutive_failures = 3
    counter = {"ticks": 0}

    def failing_tick(trial_id=None):
        counter["ticks"] += 1
        raise SubmissionFailedError("qsub down")

    runtime.tick = failing_tick
    controller.run_loop(None, None)

    assert counter["ticks"] == 3 and len(clock.sleeps) == 2
    assert runtime.state.get_study(STUDY).status == "stopped"
    assert "qsub down" in (runtime.study_dir / "STOP").read_text()
    events = [event["event_type"] for event in runtime.state.list_events(STUDY)]
    assert events == ["tick_submission_failed"] * 3 + ["study_stopped"]

    runtime, controller, clock = _controller(tmp_path / "recovers")
    outcomes = [SubmissionFailedError("blip"), None, None]

    def flaky_tick(trial_id=None):
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome
        if not outcomes:
            (runtime.study_dir / "STOP").write_text("done")

    runtime.tick = flaky_tick
    controller.run_loop(None, None)
    assert runtime.state.get_study(STUDY).status != "stopped"
    events = [event["event_type"] for event in runtime.state.list_events(STUDY)]
    assert events == ["tick_submission_failed"]
