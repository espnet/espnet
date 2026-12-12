"""Regression tests for Group 2: study and job state management & recovery."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import (
    AgentResponse,
    JobRecord,
    NodeConfig,
    ResearchGraph,
    Resources,
    StageResult,
    Trial,
)
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import get_utc_now


class _DummyAgent:
    def run(self, request, artifact_dir=None):
        return AgentResponse(status="success", content="{}")


def _make_runtime(tmp_path: Path, graph: ResearchGraph) -> AtlasGraphRuntime:
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "recipe"
    study_dir.mkdir(parents=True, exist_ok=True)
    recipe_dir.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.create(
        {
            "atlas": {
                "study_name": "s1",
                "metric": {"name": "wer", "mode": "min"},
                "budget": {
                    "max_trials": 5,
                    "max_parallel_trials": 2,
                    "max_failures": 3,
                },
                "submission": {"resources": {"gpus": 1}},
                "agent": {},
            }
        }
    )
    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    return AtlasGraphRuntime(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        config=config,
        graph=graph,
        state=state,
        agent=_DummyAgent(),
        trial_resources_default=Resources(gpus=1),
    )


def _trial(trial_id: str, status: str = "running") -> Trial:
    now = get_utc_now()
    return Trial(
        trial_id=trial_id,
        study_id="s1",
        status=status,
        config_patch={},
        resolved_config_path=None,
        rationale="",
        expected_effect="",
        risk="",
        score=None,
        score_name=None,
        decision=None,
        parent_trial_id=None,
        attempt_count=1,
        created_at=now,
        updated_at=now,
    )


def _job(
    job_id: str,
    status: str,
    *,
    trial_id: str | None = "trial_001",
    node_run_id: str | None = "run_1",
    job_type: str = "trial",
) -> JobRecord:
    now = get_utc_now()
    return JobRecord(
        job_id=job_id,
        study_id="s1",
        trial_id=trial_id,
        node_run_id=node_run_id,
        backend="local",
        external_id="12345",
        status=status,
        command_json="{}",
        resources_json='{"gpus": 1}',
        workdir=".",
        stdout_path="out.log",
        stderr_path="err.log",
        job_type=job_type,
        created_at=now,
        updated_at=now,
    )


def test_update_job_status_does_not_reopen_terminal_job(tmp_path):
    state = StateStore(tmp_path / "study")
    state.create_or_load_study("s1", tmp_path / "study")
    state.create_job(_job("job_1", "completed"))

    state.update_job_status("job_1", "running")

    jobs = state.list_jobs("s1")
    assert jobs[0].status == "completed"
    assert state.list_active_jobs("s1") == []


def test_refresh_active_jobs_replays_unreconciled_terminal_job(tmp_path):
    graph = ResearchGraph(
        name="g",
        version=1,
        start="run_trial",
        nodes={
            "run_trial": NodeConfig(
                name="run_trial",
                target="dummy.Run",
                execution="submission",
                resources=None,
                on={"failure": "debug_trial"},
            ),
            "debug_trial": NodeConfig(
                name="debug_trial",
                target="dummy.Debug",
                execution="submission",
                resources=None,
            ),
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_trial(_trial("trial_001"))
    runtime.state.create_node_run("run_1", "s1", "run_trial", trial_id="trial_001")
    runtime.state.begin_node_run("run_1")
    # Simulate crash after persisting job as failed but before reconciling run_1.
    runtime.state.create_job(_job("job_1", "failed", node_run_id="run_1"))

    runtime._refresh_active_jobs()

    assert runtime.state.get_node_run("run_1")["status"] == "failed"
    pending = runtime.state.get_pending_node_runs("s1")
    assert len(pending) == 1
    assert pending[0]["node_name"] == "debug_trial"
    assert pending[0]["trial_id"] == "trial_001"


def test_submit_job_reserves_durable_record_before_backend_call(tmp_path, monkeypatch):
    graph = ResearchGraph(
        name="g",
        version=1,
        start="run_trial",
        nodes={
            "run_trial": NodeConfig(
                name="run_trial",
                target="dummy.Run",
                execution="submission",
                resources=None,
            )
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    seen_during_submit = []

    def fake_submit(action, context):
        assert action == "submit"
        active = runtime.state.list_active_jobs("s1")
        seen_during_submit.extend((j.job_id, j.status) for j in active)
        return {"status": "submitted", "external_id": "slurm-99", "backend": "slurm"}

    monkeypatch.setattr(runtime, "_run_submission_action", fake_submit)

    record = runtime.submit_job(
        job_id="job_reserved",
        job_type="trial",
        name="trial-1",
        command=["echo", "hi"],
        workdir=tmp_path,
        stdout=tmp_path / "out.log",
        stderr=tmp_path / "err.log",
        resources=Resources(gpus=1),
        node_run_id="run_1",
    )

    assert seen_during_submit == [("job_reserved", "submitting")]
    assert record.status == "submitted"
    assert record.external_id == "slurm-99"
    assert record.backend == "slurm"

    # Abnormal case: clean rejection marks the reserved record failed.
    monkeypatch.setattr(
        runtime,
        "_run_submission_action",
        lambda action, context: {"status": "failed", "message": "quota exceeded"},
    )
    with pytest.raises(RuntimeError, match="quota exceeded"):
        runtime.submit_job(
            job_id="job_rejected",
            job_type="trial",
            name="trial-2",
            command=["echo", "hi"],
            workdir=tmp_path,
            stdout=tmp_path / "out.log",
            stderr=tmp_path / "err.log",
            resources=Resources(gpus=1),
            node_run_id="run_2",
        )
    rejected = [j for j in runtime.state.list_jobs("s1") if j.job_id == "job_rejected"]
    assert len(rejected) == 1
    assert rejected[0].status == "failed"


def test_gpu_self_controller_finalizes_deferred_study_after_releasing_job(
    tmp_path, monkeypatch
):
    graph = ResearchGraph(
        name="g",
        version=1,
        start="run_trial",
        nodes={
            "run_trial": NodeConfig(
                name="run_trial",
                target="dummy.Run",
                execution="submission",
                resources=None,
                terminal=True,
            )
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_trial(_trial("trial_001"))
    runtime.state.create_node_run("run_1", "s1", "run_trial", trial_id="trial_001")
    runtime.state.create_job(_job("job_1", "running", node_run_id="run_1"))

    def fake_run_node(**kwargs):
        result = StageResult(status="success", payload={"trial_id": "trial_001"})
        runtime.state.finish_node_run("run_1", result)
        runtime._schedule_next(
            current_node="run_trial",
            result=result,
            current_trial_id="trial_001",
            controller_mode=True,
        )
        return result

    monkeypatch.setattr(runtime, "run_node", fake_run_node)

    runtime.run_gpu_self_controller("run_trial", run_id="run_1", trial_id="trial_001")

    assert runtime.state.get_study("s1").status == "completed"


def test_advance_local_ready_nodes_recovers_orphaned_trial_local_node(
    tmp_path, monkeypatch
):
    graph = ResearchGraph(
        name="g",
        version=1,
        start="collect_result",
        nodes={
            "collect_result": NodeConfig(
                name="collect_result",
                target="dummy.Collect",
                execution="local",
                resources=None,
            )
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_trial(_trial("trial_001"))
    runtime.state.create_trial(_trial("trial_002"))
    runtime.state.create_node_run(
        "run_orphan", "s1", "collect_result", trial_id="trial_001"
    )
    runtime.state.create_node_run(
        "run_active", "s1", "collect_result", trial_id="trial_002"
    )
    # trial_002 still has an active trial job; trial_001 does not.
    runtime.state.create_job(
        _job("job_2", "running", trial_id="trial_002", node_run_id="run_train_2")
    )

    executed = []

    def fake_run_node(**kwargs):
        executed.append(kwargs["run_id"])
        runtime.state.finish_node_run(kwargs["run_id"], StageResult(status="success"))
        return StageResult(status="success")

    monkeypatch.setattr(runtime, "run_node", fake_run_node)
    monkeypatch.setattr(runtime, "_submit_pending_trial_nodes", lambda: None)

    runtime._advance_local_ready_nodes(trial_id=None)

    assert executed == ["run_orphan"]


def test_tick_resumes_stopped_study_after_invalid_agent_response(tmp_path, monkeypatch):
    graph = ResearchGraph(
        name="g",
        version=1,
        start="analyze",
        nodes={
            "analyze": NodeConfig(
                name="analyze",
                target="dummy.Analyze",
                execution="local",
                resources=None,
                terminal=True,
            )
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_node_run("run_1", "s1", "analyze", trial_id=None)
    runtime.state.begin_node_run("run_1")
    runtime.state.finish_node_run(
        "run_1",
        StageResult(
            status="failure",
            message="invalid reply",
            payload={"invalid_agent_response": True},
        ),
    )
    runtime.state.update_study_status("s1", "stopped")

    executed = []

    def fake_run_node(**kwargs):
        executed.append((kwargs["node_name"], kwargs["trial_id"]))
        runtime.state.finish_node_run(kwargs["run_id"], StageResult(status="success"))
        return StageResult(status="success")

    monkeypatch.setattr(runtime, "run_node", fake_run_node)
    monkeypatch.setattr(runtime, "_submit_pending_trial_nodes", lambda: None)

    runtime.tick()

    assert runtime.state.get_study("s1").status == "running"
    assert executed == [("analyze", None)]


def test_tick_resumes_invalid_agent_response_even_after_later_ordinary_failure(
    tmp_path, monkeypatch
):
    """Select the invalid-agent-response run even if another run failed later."""
    graph = ResearchGraph(
        name="g",
        version=1,
        start="analyze",
        nodes={
            "analyze": NodeConfig(
                name="analyze",
                target="dummy.Analyze",
                execution="local",
                resources=None,
                terminal=True,
            ),
            "run_trial": NodeConfig(
                name="run_trial",
                target="dummy.RunTrial",
                execution="submission",
                resources=None,
                terminal=True,
            ),
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_node_run("run_1", "s1", "analyze", trial_id=None)
    runtime.state.begin_node_run("run_1")
    runtime.state.finish_node_run(
        "run_1",
        StageResult(
            status="failure",
            message="invalid reply",
            payload={"invalid_agent_response": True},
        ),
    )
    # A later ordinary trial failure while draining must not hide run_1.
    runtime.state.create_node_run("run_2", "s1", "run_trial", trial_id="t1")
    runtime.state.begin_node_run("run_2")
    runtime.state.finish_node_run(
        "run_2",
        StageResult(status="failure", message="OOM"),
    )
    runtime.state.update_study_status("s1", "stopped")

    executed = []

    def fake_run_node(**kwargs):
        executed.append((kwargs["node_name"], kwargs["trial_id"]))
        runtime.state.finish_node_run(kwargs["run_id"], StageResult(status="success"))
        return StageResult(status="success")

    monkeypatch.setattr(runtime, "run_node", fake_run_node)
    monkeypatch.setattr(runtime, "_submit_pending_trial_nodes", lambda: None)

    runtime.tick()

    assert runtime.state.get_study("s1").status == "running"
    assert executed == [("analyze", None)]


def test_local_stage_exception_records_failed_node(tmp_path, monkeypatch):
    """An exception cannot leave a claimed local node permanently running."""

    class BrokenStage:
        def execute(self, context):
            raise RuntimeError("broken stage")

    monkeypatch.setattr(
        "espnet3.bin.atlas.core.scheduler.load_stage_class", lambda *a, **k: BrokenStage
    )
    node = NodeConfig(
        name="broken",
        target="stage.Broken",
        execution="local",
        resources=None,
        terminal=True,
    )
    graph = ResearchGraph(name="g", version=1, start="broken", nodes={"broken": node})
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_node_run("run", "s1", "broken")
    runtime._advance_local_ready_nodes()
    result = runtime.state.get_node_run("run")
    assert result["status"] == "failed"
    assert result["result_status"] == "failure"
    assert runtime.state.get_study("s1").status == "failed"


def test_local_stage_setup_error_releases_claim(tmp_path, monkeypatch):
    """An import error after claiming a node records failure before propagating."""

    def fail(*args, **kwargs):
        raise RuntimeError("cannot load stage")

    monkeypatch.setattr("espnet3.bin.atlas.core.scheduler.load_stage_class", fail)
    node = NodeConfig(
        name="broken",
        target="stage.Broken",
        execution="local",
        resources=None,
        terminal=True,
    )
    graph = ResearchGraph(name="g", version=1, start="broken", nodes={"broken": node})
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_node_run("run", "s1", "broken")
    with pytest.raises(RuntimeError, match="cannot load stage"):
        runtime._advance_local_ready_nodes()
    assert runtime.state.get_node_run("run")["status"] == "failed"


def test_local_successor_is_not_executed_if_another_controller_claimed_it(
    tmp_path, monkeypatch
):
    """Immediate routing must respect the same claim as a polling controller."""
    nodes = {
        "first": NodeConfig(
            name="first",
            target="stage.First",
            execution="local",
            resources=None,
            on={"success": "second"},
        ),
        "second": NodeConfig(
            name="second",
            target="stage.Second",
            execution="local",
            resources=None,
            terminal=True,
        ),
    }
    runtime = _make_runtime(
        tmp_path, ResearchGraph(name="g", version=1, start="first", nodes=nodes)
    )
    calls = []
    monkeypatch.setattr(runtime.state, "claim_pending_node_run", lambda run_id: False)
    monkeypatch.setattr(runtime, "run_node", lambda **kwargs: calls.append(kwargs))
    runtime._schedule_next("first", StageResult(status="success"), None, True)
    assert calls == []
    assert runtime.state.get_pending_node_runs("s1")[0]["node_name"] == "second"


def test_cancelled_pre_dispatch_submission_releases_reservation(tmp_path, monkeypatch):
    """A known cancellation never leaves a submitting reservation active."""
    from espnet3.bin.atlas.core import SubmissionCancelledError

    graph = ResearchGraph(name="g", version=1, start="n", nodes={})
    runtime = _make_runtime(tmp_path, graph)

    def cancel(*args, **kwargs):
        raise SubmissionCancelledError("stopped")

    monkeypatch.setattr(runtime, "_run_submission_action", cancel)
    with pytest.raises(SubmissionCancelledError):
        runtime.submit_job(
            job_id="job",
            job_type="trial",
            name="n",
            command=["true"],
            workdir=tmp_path,
            stdout=tmp_path / "out",
            stderr=tmp_path / "err",
            resources=Resources(),
            node_run_id="run",
        )
    job = runtime.state.find_job_by_node_run("run")
    assert job.status == "cancelled"
    assert job.external_id is None
    assert runtime.state.list_active_jobs("s1") == []


def test_pre_dispatch_cancellation_keeps_node_pending_for_resume(tmp_path):
    """A job that was never launched must not fail its node during reconciliation."""
    graph = ResearchGraph(name="g", version=1, start="n", nodes={})
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_node_run("run", "s1", "n")
    job = _job("job", "cancelled", trial_id=None, node_run_id="run")
    job.external_id = None
    runtime.state.create_job(job)
    runtime._reconcile_unreconciled_terminal_jobs()
    assert runtime.state.get_node_run("run")["status"] == "pending"


def test_reconciling_a_terminal_job_twice_routes_only_one_successor(tmp_path):
    """Two ticks observing the same still-open node run must not both route.

    Both ticks can read the node run as "running" before either writes its
    terminal status (the check in ``_reconcile_terminal_job`` and the write
    in ``finish_node_run`` are not one atomic step from the caller's view).
    ``finish_node_run`` must still refuse the second write so only one
    successor node run is created for the one terminal job.
    """
    graph = ResearchGraph(
        name="g",
        version=1,
        start="run_trial",
        nodes={
            "run_trial": NodeConfig(
                name="run_trial",
                target="dummy.Run",
                execution="submission",
                resources=None,
                on={"success": "measure"},
            ),
            "measure": NodeConfig(
                name="measure",
                target="dummy.Measure",
                execution="submission",
                resources=None,
            ),
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    runtime.state.create_trial(_trial("trial_001"))
    runtime.state.create_node_run("run_1", "s1", "run_trial", trial_id="trial_001")
    runtime.state.begin_node_run("run_1")
    job = _job("job_1", "completed", node_run_id="run_1")
    runtime.state.create_job(job)

    # Simulate two ticks both observing run_1 as still open before either
    # finishes it: call the reconciliation twice for the same job/status.
    runtime._reconcile_terminal_job(job, "completed")
    runtime._reconcile_terminal_job(job, "completed")

    pending = runtime.state.get_pending_node_runs("s1")
    assert len(pending) == 1
    assert pending[0]["node_name"] == "measure"


def test_schedule_next_advances_a_long_local_self_loop_without_recursing(
    tmp_path, monkeypatch
):
    """A self-looping local node with no budget guard must not grow the stack.

    ``propose_trial`` routing ``duplicate`` back to itself has no natural
    stop: previously each hop recursed through ``run_node`` ->
    ``_schedule_next`` -> ``run_node``, two stack frames per hop, so a long
    run of duplicates could raise ``RecursionError``. ``_schedule_next`` now
    advances the chain in a loop instead. To prove that cheaply (each hop
    here does real, somewhat slow StateStore I/O), the recursion limit is
    lowered rather than run for thousands of hops: with the old recursive
    design, a limit this low would raise ``RecursionError`` after only a
    few dozen hops; with the loop, hop count has no effect on stack depth
    at all.
    """
    graph = ResearchGraph(
        name="g",
        version=1,
        start="propose_trial",
        nodes={
            "propose_trial": NodeConfig(
                name="propose_trial",
                target="dummy.Propose",
                execution="local",
                resources=None,
                on={"duplicate": "propose_trial", "success": "run_trial"},
            ),
            "run_trial": NodeConfig(
                name="run_trial",
                target="dummy.Run",
                execution="submission",
                resources=None,
            ),
        },
    )
    runtime = _make_runtime(tmp_path, graph)
    hops = 100
    calls = {"n": 0}

    def fake_execute_node_stage(node_name, run_id, trial_id, attempt_id, *a, **k):
        calls["n"] += 1
        runtime.state.finish_node_run(run_id, StageResult(status="duplicate"))
        if calls["n"] >= hops:
            return StageResult(status="success"), False
        return StageResult(status="duplicate"), False

    monkeypatch.setattr(runtime, "_execute_node_stage", fake_execute_node_stage)
    runtime.state.create_node_run("run_0", "s1", "propose_trial")
    runtime.state.claim_pending_node_run("run_0")

    original_limit = sys.getrecursionlimit()
    # Comfortably below the current call depth (pytest + asyncio-free call
    # chain here is well under this already) but far above what one loop
    # iteration of _schedule_next itself needs, so only *repeated* recursion
    # across hops would trip it.
    sys.setrecursionlimit(max(original_limit // 20, 60))
    try:
        runtime._schedule_next(
            current_node="propose_trial",
            result=StageResult(status="duplicate"),
            current_trial_id=None,
            controller_mode=True,
        )
    finally:
        sys.setrecursionlimit(original_limit)

    assert calls["n"] == hops
    pending = runtime.state.get_pending_node_runs("s1")
    assert len(pending) == 1
    assert pending[0]["node_name"] == "run_trial"
