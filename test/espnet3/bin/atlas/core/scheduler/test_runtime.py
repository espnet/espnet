"""Tests for the graph runtime: node execution, routing, recovery and bootstrap."""

from __future__ import annotations

import sys

import pytest

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.core.scheduler.skills import find_skill_path
from test.espnet3.bin.atlas._helpers import (
    STUDY,
    make_graph,
    make_job,
    make_node,
    make_runtime,
    make_trial,
)


def _finish_and_succeed(runtime, executed=None):
    """Return a ``run_node`` double that records the call and finishes the run."""

    def fake_run_node(**kwargs):
        if executed is not None:
            executed.append(kwargs)
        runtime.state.finish_node_run(kwargs["run_id"], StageResult(status="success"))
        return StageResult(status="success")

    return fake_run_node


def _no_submission():
    """A ``submit_pending_trial_nodes`` double that submits nothing."""


def test_gpu_self_controller_finalizes_deferred_study_after_releasing_job(
    tmp_path, monkeypatch
):
    """The GPU job marks its own job finished before the study can complete."""
    graph = make_graph(make_node("run_trial", "submission", terminal=True))
    runtime = make_runtime(tmp_path, graph)
    runtime.state.create_trial(make_trial("trial_001", status="running"))
    runtime.state.create_node_run("run_1", STUDY, "run_trial", trial_id="trial_001")
    runtime.state.create_job(
        make_job("job_1", "running", trial_id="trial_001", node_run_id="run_1")
    )

    def fake_run_node(**kwargs):
        result = StageResult(status="success", payload={"trial_id": "trial_001"})
        runtime.state.finish_node_run("run_1", result)
        runtime.schedule_next("run_trial", result, "trial_001", controller_mode=True)
        return result

    monkeypatch.setattr(runtime, "run_node", fake_run_node)
    runtime.run_gpu_self_controller("run_trial", run_id="run_1", trial_id="trial_001")
    assert runtime.state.get_study(STUDY).status == "completed"


@pytest.mark.parametrize("execution", ["submission", "local"])
def test_run_worker_node_dispatches_by_execution_mode(tmp_path, monkeypatch, execution):
    """Submission nodes run as their own GPU controller; local nodes run plainly."""
    runtime = make_runtime(tmp_path, make_graph(make_node("n", execution)))
    calls = []

    def record(kind):
        def run(**kwargs):
            calls.append((kind, kwargs))
            return StageResult(status="success")

        return run

    monkeypatch.setattr(runtime, "run_gpu_self_controller", record("gpu"))
    monkeypatch.setattr(runtime, "run_node", record("node"))
    runtime.run_worker_node("n", "run_1", trial_id="t1", attempt_id="attempt_000002")
    ((kind, kwargs),) = calls
    assert kind == ("gpu" if execution == "submission" else "node")
    assert (kwargs["node_name"], kwargs["run_id"]) == ("n", "run_1")
    if kind == "node":
        assert kwargs["controller_mode"] is False


def test_advance_local_ready_nodes_recovers_orphaned_trial_local_node(
    tmp_path, monkeypatch
):
    """A trial whose job is still active keeps its local node; orphans are run."""
    runtime = make_runtime(tmp_path, make_graph(make_node("collect_result")))
    for trial_id, run_id in (("trial_001", "run_orphan"), ("trial_002", "run_active")):
        runtime.state.create_trial(make_trial(trial_id, status="running"))
        runtime.state.create_node_run(
            run_id, STUDY, "collect_result", trial_id=trial_id
        )
    runtime.state.create_job(
        make_job("job_2", "running", trial_id="trial_002", node_run_id="run_train_2")
    )
    executed = []
    monkeypatch.setattr(runtime, "run_node", _finish_and_succeed(runtime, executed))
    monkeypatch.setattr(runtime.jobs, "submit_pending_trial_nodes", _no_submission)

    runtime._advance_local_ready_nodes(trial_id=None)

    assert [call["run_id"] for call in executed] == ["run_orphan"]


@pytest.mark.parametrize("later_failure", [False, True])
def test_tick_resumes_stopped_study_after_invalid_agent_response(
    tmp_path, monkeypatch, later_failure
):
    """Resume retries the invalid-agent-response run, even after a later failure."""
    graph = make_graph(
        make_node("analyze", terminal=True),
        make_node("run_trial", "submission", terminal=True),
    )
    runtime = make_runtime(tmp_path, graph)
    runtime.state.create_node_run("run_1", STUDY, "analyze")
    runtime.state.begin_node_run("run_1")
    runtime.state.finish_node_run(
        "run_1",
        StageResult(
            status="failure", message="bad", payload={"invalid_agent_response": True}
        ),
    )
    if later_failure:
        runtime.state.create_node_run("run_2", STUDY, "run_trial", trial_id="t1")
        runtime.state.begin_node_run("run_2")
        runtime.state.finish_node_run("run_2", StageResult(status="failure"))
    runtime.state.update_study_status(STUDY, "stopped")
    executed = []
    monkeypatch.setattr(runtime, "run_node", _finish_and_succeed(runtime, executed))
    monkeypatch.setattr(runtime.jobs, "submit_pending_trial_nodes", _no_submission)

    runtime.tick()

    assert runtime.state.get_study(STUDY).status == "running"
    assert [(call["node_name"], call["trial_id"]) for call in executed] == [
        ("analyze", None)
    ]


@pytest.mark.parametrize("fail_in", ["execute", "load"])
def test_local_stage_exception_records_failed_node(tmp_path, monkeypatch, fail_in):
    """A raising stage (or stage import) cannot leave a claimed node running."""

    class BrokenStage:
        def execute(self, context):
            raise RuntimeError("broken stage")

    def broken_loader(*args, **kwargs):
        if fail_in == "load":
            raise RuntimeError("cannot load stage")
        return BrokenStage

    monkeypatch.setattr(
        "espnet3.bin.atlas.core.scheduler.runtime.load_stage_class", broken_loader
    )
    runtime = make_runtime(tmp_path, make_graph(make_node("broken", terminal=True)))
    runtime.state.create_node_run("run", STUDY, "broken")
    if fail_in == "load":
        with pytest.raises(RuntimeError, match="cannot load stage"):
            runtime._advance_local_ready_nodes()
    else:
        runtime._advance_local_ready_nodes()
        assert runtime.state.get_study(STUDY).status == "failed"
    assert runtime.state.get_node_run("run")["status"] == "failed"


def test_local_successor_is_not_executed_if_another_controller_claimed_it(
    tmp_path, monkeypatch
):
    """Immediate routing respects the same claim as a polling controller."""
    graph = make_graph(
        make_node("first", on={"success": "second"}), make_node("second", terminal=True)
    )
    runtime = make_runtime(tmp_path, graph)
    calls = []

    def already_claimed(run_id):
        return False

    def record_run(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(runtime.state, "claim_pending_node_run", already_claimed)
    monkeypatch.setattr(runtime, "run_node", record_run)
    runtime.schedule_next("first", StageResult(status="success"), None, True)
    assert calls == []
    assert runtime.state.get_pending_node_runs(STUDY)[0]["node_name"] == "second"


def test_schedule_next_advances_a_long_local_self_loop_without_recursing(
    tmp_path, monkeypatch
):
    """A self-looping local node is advanced in a loop, not by recursion."""
    graph = make_graph(
        make_node(
            "propose_trial", on={"duplicate": "propose_trial", "success": "run_trial"}
        ),
        make_node("run_trial", "submission"),
    )
    runtime = make_runtime(tmp_path, graph)
    hops, calls = 100, {"n": 0}

    def fake_execute_node_stage(node_name, run_id, trial_id, attempt_id, *a, **k):
        calls["n"] += 1
        runtime.state.finish_node_run(run_id, StageResult(status="duplicate"))
        status = "success" if calls["n"] >= hops else "duplicate"
        return StageResult(status=status), False

    monkeypatch.setattr(runtime, "_execute_node_stage", fake_execute_node_stage)
    runtime.state.create_node_run("run_0", STUDY, "propose_trial")
    runtime.state.claim_pending_node_run("run_0")
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit // 20, 60))
    try:
        runtime.schedule_next(
            "propose_trial", StageResult(status="duplicate"), None, controller_mode=True
        )
    finally:
        sys.setrecursionlimit(limit)
    assert calls["n"] == hops
    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert pending["node_name"] == "run_trial"


def test_duplicate_proposal_routes_back_and_failures_count_toward_budget(tmp_path):
    """A ``duplicate`` route re-proposes; failed trials count toward max_failures."""
    graph = make_graph(make_node("propose_trial", on={"duplicate": "propose_trial"}))
    runtime = make_runtime(tmp_path, graph, budget={"max_trials": 5, "max_failures": 2})

    runtime.schedule_next("propose_trial", StageResult(status="duplicate"), None)

    assert runtime.state.get_study(STUDY).status != "completed"
    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert pending["node_name"] == "propose_trial"

    runtime.state.create_trial(make_trial("trial_001", status="failed"))
    runtime.state.create_trial(
        make_trial("trial_002", status="failed", parent_trial_id="trial_001")
    )
    assert runtime.should_stop() is True


def test_packaged_skill_resolves_and_recipe_override_wins(tmp_path):
    """Packaged skills load anywhere; a recipe ``.agents/skills`` copy overrides."""
    name = "atlas_hyperparameter_search_research_context"
    assert find_skill_path(tmp_path, name).read_text(encoding="utf-8")
    custom = tmp_path / ".agents" / "skills" / name / "SKILL.md"
    custom.parent.mkdir(parents=True)
    custom.write_text("recipe override", encoding="utf-8")
    assert find_skill_path(tmp_path, name).read_text() == "recipe override"
    with pytest.raises(FileNotFoundError):
        find_skill_path(tmp_path, "atlas_missing_skill")


def test_a_stopped_study_is_not_marked_completed_by_an_unrouted_failure(tmp_path):
    """A stage that stopped the study ends routing without completing the study."""
    graph = make_graph(make_node("propose_trial", role="proposal", on={}))
    runtime = make_runtime(tmp_path, graph)
    runtime.stop_study("agent down", task="propose")

    runtime.schedule_next("propose_trial", StageResult(status="failure"), None)

    assert runtime.state.get_study(STUDY).status == "stopped"
    assert runtime.stop_requested()
    events = [event["event_type"] for event in runtime.state.list_events(STUDY)]
    assert "study_completed" not in events and "study_stopped" in events
