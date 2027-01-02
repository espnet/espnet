"""Tests for the graph runtime: routing, job reconciliation, budget and recovery."""

from __future__ import annotations

import sys

import pytest

from espnet3.bin.atlas.core import SubmissionCancelledError
from espnet3.bin.atlas.core.models import Resources, StageResult
from espnet3.bin.atlas.core.scheduler import _find_skill_path
from test.espnet3.bin.atlas._helpers import (
    STUDY,
    _graph,
    _job,
    _make_runtime,
    _node,
    _trial,
)


def _trial_runtime(tmp_path, graph, trial_id="trial_001", run_id="run_1"):
    """Build a runtime with one running trial and one begun node run for it."""
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_trial(_trial(trial_id, status="running", attempt_count=1))
    runtime.state.create_node_run(run_id, STUDY, graph.start, trial_id=trial_id)
    runtime.state.begin_node_run(run_id)
    return runtime


def _finish_and_succeed(runtime, executed=None):
    """Return a ``run_node`` double that records the call and finishes the run."""

    def fake_run_node(**kwargs):
        if executed is not None:
            executed.append(kwargs)
        runtime.state.finish_node_run(kwargs["run_id"], StageResult(status="success"))
        return StageResult(status="success")

    return fake_run_node


def test_refresh_active_jobs_replays_unreconciled_terminal_job(tmp_path):
    """A job persisted as failed before its node run was reconciled is replayed."""
    graph = _graph(
        _node("run_trial", "submission", on={"failure": "debug_trial"}),
        _node("debug_trial", "submission"),
    )
    runtime = _trial_runtime(tmp_path, graph)
    runtime.state.create_job(
        _job("job_1", "failed", trial_id="trial_001", node_run_id="run_1")
    )

    runtime._refresh_active_jobs()

    assert runtime.state.get_node_run("run_1")["status"] == "failed"
    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert (pending["node_name"], pending["trial_id"]) == ("debug_trial", "trial_001")


def test_reconciling_a_terminal_job_twice_routes_only_one_successor(tmp_path):
    """Two ticks observing the same open node run must not both route."""
    graph = _graph(
        _node("run_trial", "submission", on={"success": "measure"}),
        _node("measure", "submission"),
    )
    runtime = _trial_runtime(tmp_path, graph)
    job = _job("job_1", "completed", trial_id="trial_001", node_run_id="run_1")
    runtime.state.create_job(job)

    runtime._reconcile_terminal_job(job, "completed")
    runtime._reconcile_terminal_job(job, "completed")

    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert pending["node_name"] == "measure"


def test_pre_dispatch_cancellation_keeps_node_pending_for_resume(tmp_path):
    """A job that was never launched must not fail its node run."""
    runtime = _make_runtime(tmp_path, _graph(_node("n")))
    runtime.state.create_node_run("run", STUDY, "n")
    runtime.state.create_job(
        _job("job", "cancelled", node_run_id="run", external_id=None)
    )
    runtime._reconcile_unreconciled_terminal_jobs()
    assert runtime.state.get_node_run("run")["status"] == "pending"


def test_submit_job_reserves_record_then_marks_failed_or_cancelled(
    tmp_path, monkeypatch
):
    """A ``submitting`` record exists during the agent call; rejections are recorded."""
    runtime = _make_runtime(tmp_path, _graph(_node("run_trial", "submission")))
    seen = []

    def fake_submit(action, context):
        seen.extend((j.job_id, j.status) for j in runtime.state.list_active_jobs(STUDY))
        return {"status": "submitted", "external_id": "slurm-99", "backend": "slurm"}

    def submit(job_id, node_run_id):
        return runtime.submit_job(
            job_id=job_id,
            job_type="trial",
            name="n",
            command=["true"],
            workdir=tmp_path,
            stdout=tmp_path / "out",
            stderr=tmp_path / "err",
            resources=Resources(gpus=1),
            node_run_id=node_run_id,
        )

    monkeypatch.setattr(runtime, "_run_submission_action", fake_submit)
    record = submit("job_reserved", "run_1")
    assert seen == [("job_reserved", "submitting")]
    assert (record.status, record.external_id, record.backend) == (
        "submitted",
        "slurm-99",
        "slurm",
    )

    monkeypatch.setattr(
        runtime,
        "_run_submission_action",
        lambda *_: {"status": "failed", "message": "quota exceeded"},
    )
    with pytest.raises(RuntimeError, match="quota exceeded"):
        submit("job_rejected", "run_2")
    assert runtime.state.find_job_by_node_run("run_2").status == "failed"

    def cancel(*_):
        raise SubmissionCancelledError("stopped")

    monkeypatch.setattr(runtime, "_run_submission_action", cancel)
    with pytest.raises(SubmissionCancelledError):
        submit("job_cancelled", "run_3")
    job = runtime.state.find_job_by_node_run("run_3")
    assert (job.status, job.external_id) == ("cancelled", None)
    assert "job_cancelled" not in {
        j.job_id for j in runtime.state.list_active_jobs(STUDY)
    }


def test_gpu_self_controller_finalizes_deferred_study_after_releasing_job(
    tmp_path, monkeypatch
):
    """The GPU job marks its own job finished before the study can complete."""
    graph = _graph(_node("run_trial", "submission", terminal=True))
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_trial(_trial("trial_001", status="running"))
    runtime.state.create_node_run("run_1", STUDY, "run_trial", trial_id="trial_001")
    runtime.state.create_job(
        _job("job_1", "running", trial_id="trial_001", node_run_id="run_1")
    )

    def fake_run_node(**kwargs):
        result = StageResult(status="success", payload={"trial_id": "trial_001"})
        runtime.state.finish_node_run("run_1", result)
        runtime._schedule_next("run_trial", result, "trial_001", controller_mode=True)
        return result

    monkeypatch.setattr(runtime, "run_node", fake_run_node)
    runtime.run_gpu_self_controller("run_trial", run_id="run_1", trial_id="trial_001")
    assert runtime.state.get_study(STUDY).status == "completed"


def test_advance_local_ready_nodes_recovers_orphaned_trial_local_node(
    tmp_path, monkeypatch
):
    """A trial whose job is still active keeps its local node; orphans are run."""
    runtime = _make_runtime(tmp_path, _graph(_node("collect_result")))
    for trial_id, run_id in (("trial_001", "run_orphan"), ("trial_002", "run_active")):
        runtime.state.create_trial(_trial(trial_id, status="running"))
        runtime.state.create_node_run(
            run_id, STUDY, "collect_result", trial_id=trial_id
        )
    runtime.state.create_job(
        _job("job_2", "running", trial_id="trial_002", node_run_id="run_train_2")
    )
    executed = []
    monkeypatch.setattr(runtime, "run_node", _finish_and_succeed(runtime, executed))
    monkeypatch.setattr(runtime, "_submit_pending_trial_nodes", lambda: None)

    runtime._advance_local_ready_nodes(trial_id=None)

    assert [call["run_id"] for call in executed] == ["run_orphan"]


def test_parallel_slot_accounting_counts_all_active_trial_jobs(tmp_path, monkeypatch):
    """Custom submission node names still occupy parallel slots."""
    runtime = _make_runtime(
        tmp_path,
        _graph(_node("train_model", "submission")),
        budget={"max_trials": 5, "max_parallel_trials": 1},
    )
    runtime.state.create_node_run("run_1", STUDY, "train_model", trial_id="trial_001")
    runtime.state.create_node_run("run_2", STUDY, "train_model", trial_id="trial_002")
    runtime.state.create_job(
        _job("job_1", "running", trial_id="trial_001", node_run_id="run_1")
    )
    submitted = []
    monkeypatch.setattr(runtime, "submit_job", lambda **kw: submitted.append(kw))

    runtime._submit_pending_trial_nodes()

    assert submitted == []


@pytest.mark.parametrize("later_failure", [False, True])
def test_tick_resumes_stopped_study_after_invalid_agent_response(
    tmp_path, monkeypatch, later_failure
):
    """Resume retries the invalid-agent-response run, even after a later failure."""
    graph = _graph(
        _node("analyze", terminal=True),
        _node("run_trial", "submission", terminal=True),
    )
    runtime = _make_runtime(tmp_path, graph)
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
    monkeypatch.setattr(runtime, "_submit_pending_trial_nodes", lambda: None)

    runtime.tick()

    assert runtime.state.get_study(STUDY).status == "running"
    assert [(c["node_name"], c["trial_id"]) for c in executed] == [("analyze", None)]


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
        "espnet3.bin.atlas.core.scheduler.load_stage_class", broken_loader
    )
    runtime = _make_runtime(tmp_path, _graph(_node("broken", terminal=True)))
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
    graph = _graph(
        _node("first", on={"success": "second"}), _node("second", terminal=True)
    )
    runtime = _make_runtime(tmp_path, graph)
    calls = []
    monkeypatch.setattr(runtime.state, "claim_pending_node_run", lambda run_id: False)
    monkeypatch.setattr(runtime, "run_node", lambda **kwargs: calls.append(kwargs))
    runtime._schedule_next("first", StageResult(status="success"), None, True)
    assert calls == []
    assert runtime.state.get_pending_node_runs(STUDY)[0]["node_name"] == "second"


def test_schedule_next_advances_a_long_local_self_loop_without_recursing(
    tmp_path, monkeypatch
):
    """A self-looping local node is advanced in a loop, not by recursion."""
    graph = _graph(
        _node(
            "propose_trial", on={"duplicate": "propose_trial", "success": "run_trial"}
        ),
        _node("run_trial", "submission"),
    )
    runtime = _make_runtime(tmp_path, graph)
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
        runtime._schedule_next(
            "propose_trial", StageResult(status="duplicate"), None, controller_mode=True
        )
    finally:
        sys.setrecursionlimit(limit)
    assert calls["n"] == hops
    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert pending["node_name"] == "run_trial"


def test_duplicate_proposal_routes_back_and_failures_count_toward_budget(tmp_path):
    """A ``duplicate`` route re-proposes; failed trials count toward max_failures."""
    graph = _graph(_node("propose_trial", on={"duplicate": "propose_trial"}))
    runtime = _make_runtime(
        tmp_path, graph, budget={"max_trials": 5, "max_failures": 2}
    )

    runtime._schedule_next("propose_trial", StageResult(status="duplicate"), None)

    assert runtime.state.get_study(STUDY).status != "completed"
    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert pending["node_name"] == "propose_trial"

    runtime.state.create_trial(_trial("trial_001", status="failed"))
    runtime.state.create_trial(
        _trial("trial_002", status="failed", parent_trial_id="trial_001")
    )
    assert runtime.should_stop() is True


@pytest.mark.parametrize("tick", [False, True])
def test_reconcile_jobs_applies_reported_statuses(tmp_path, monkeypatch, tick):
    """Trial jobs that ended are routed; tick jobs only get their status corrected."""
    graph = _graph(
        _node("run_trial", "submission", on={"failure": "debug_trial"}),
        _node("debug_trial", "submission"),
    )
    runtime = _trial_runtime(tmp_path, graph)
    job_type = "tick" if tick else "trial"
    job = _job(
        "job_1", "running", job_type=job_type, trial_id="trial_001", node_run_id="run_1"
    )
    same = _job("job_2", "running", job_type=job_type, external_id="ext_2")
    runtime.state.create_job(job)
    runtime.state.create_job(same)
    monkeypatch.setattr(
        runtime,
        "_query_job_statuses",
        lambda jobs: {"job_1": "failed", "job_2": "running"},
    )

    runtime.reconcile_tick_jobs() if tick else runtime._refresh_active_jobs()

    assert runtime.state.list_jobs(STUDY)[0].status == "failed"
    events = [e["event_type"] for e in runtime.state.list_events(STUDY)]
    if tick:
        assert events == ["tick_job_state_reconciled"]
        assert runtime.state.get_node_run("run_1")["status"] == "running"
    else:
        assert runtime.state.get_node_run("run_1")["status"] == "failed"
        assert (
            runtime.state.get_pending_node_runs(STUDY)[0]["node_name"] == "debug_trial"
        )


def test_packaged_skill_resolves_and_recipe_override_wins(tmp_path):
    """Packaged skills load anywhere; a recipe ``.agents/skills`` copy overrides."""
    name = "atlas_hyperparameter_search_research_context"
    assert _find_skill_path(tmp_path, name).read_text(encoding="utf-8")
    custom = tmp_path / ".agents" / "skills" / name / "SKILL.md"
    custom.parent.mkdir(parents=True)
    custom.write_text("recipe override", encoding="utf-8")
    assert _find_skill_path(tmp_path, name).read_text() == "recipe override"
    with pytest.raises(FileNotFoundError):
        _find_skill_path(tmp_path, "atlas_missing_skill")
