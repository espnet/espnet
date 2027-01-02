"""Tests for the job manager: submission, reconciliation and slot accounting."""

from __future__ import annotations

import json

import pytest

from espnet3.bin.atlas.core import SubmissionCancelledError, SubmissionFailedError
from espnet3.bin.atlas.core.models import Resources
from test.espnet3.bin.atlas._helpers import (
    STUDY,
    load_yaml,
    make_graph,
    make_job,
    make_node,
    make_runtime,
    make_trial,
)


def _trial_runtime(tmp_path, graph, trial_id="trial_001", run_id="run_1"):
    """Build a runtime with one running trial and one begun node run for it."""
    runtime = make_runtime(tmp_path, graph)
    runtime.state.create_trial(make_trial(trial_id, status="running", attempt_count=1))
    runtime.state.create_node_run(run_id, STUDY, graph.start, trial_id=trial_id)
    runtime.state.begin_node_run(run_id)
    return runtime


def _accepting_submission(runtime):
    """Return a ``submit`` double that records a submitted ``pbs`` job."""

    def submit(**kwargs):
        job = make_job(kwargs["job_id"], job_type=kwargs["job_type"], backend="pbs")
        runtime.state.create_job(job)
        return job

    return submit


def test_refresh_active_replays_unreconciled_terminal_job(tmp_path):
    """A job persisted as failed before its node run was reconciled is replayed."""
    graph = make_graph(
        make_node("run_trial", "submission", on={"failure": "debug_trial"}),
        make_node("debug_trial", "submission"),
    )
    runtime = _trial_runtime(tmp_path, graph)
    runtime.state.create_job(
        make_job("job_1", "failed", trial_id="trial_001", node_run_id="run_1")
    )

    runtime.jobs.refresh_active()

    assert runtime.state.get_node_run("run_1")["status"] == "failed"
    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert (pending["node_name"], pending["trial_id"]) == ("debug_trial", "trial_001")


def test_reconciling_a_terminal_job_twice_routes_only_one_successor(tmp_path):
    """Two ticks observing the same open node run must not both route."""
    graph = make_graph(
        make_node("run_trial", "submission", on={"success": "measure"}),
        make_node("measure", "submission"),
    )
    runtime = _trial_runtime(tmp_path, graph)
    job = make_job("job_1", "completed", trial_id="trial_001", node_run_id="run_1")
    runtime.state.create_job(job)

    runtime.jobs.reconcile_terminal(job, "completed")
    runtime.jobs.reconcile_terminal(job, "completed")

    (pending,) = runtime.state.get_pending_node_runs(STUDY)
    assert pending["node_name"] == "measure"


def test_pre_dispatch_cancellation_keeps_node_pending_for_resume(tmp_path):
    """A job that was never launched must not fail its node run."""
    runtime = make_runtime(tmp_path, make_graph(make_node("n")))
    runtime.state.create_node_run("run", STUDY, "n")
    runtime.state.create_job(
        make_job("job", "cancelled", node_run_id="run", external_id=None)
    )
    runtime.jobs.refresh_active()
    assert runtime.state.get_node_run("run")["status"] == "pending"


def test_submit_reserves_record_then_marks_failed_or_cancelled(tmp_path, monkeypatch):
    """A ``submitting`` record exists during the agent call; rejections are recorded."""
    runtime = make_runtime(tmp_path, make_graph(make_node("run_trial", "submission")))
    seen = []

    def fake_submit(action, context):
        active = runtime.state.list_active_jobs(STUDY)
        seen.extend((job.job_id, job.status) for job in active)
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

    monkeypatch.setattr(runtime.jobs, "run_submission_action", fake_submit)
    record = submit("job_reserved", "run_1")
    assert seen == [("job_reserved", "submitting")]
    assert (record.status, record.external_id, record.backend) == (
        "submitted",
        "slurm-99",
        "slurm",
    )

    def reject_submission(action, context):
        return {"status": "failed", "message": "quota exceeded"}

    monkeypatch.setattr(runtime.jobs, "run_submission_action", reject_submission)
    with pytest.raises(SubmissionFailedError, match="quota exceeded"):
        submit("job_rejected", "run_2")
    assert runtime.state.find_job_by_node_run("run_2").status == "failed"

    def cancel_submission(action, context):
        raise SubmissionCancelledError("stopped")

    monkeypatch.setattr(runtime.jobs, "run_submission_action", cancel_submission)
    with pytest.raises(SubmissionCancelledError):
        submit("job_cancelled", "run_3")
    job = runtime.state.find_job_by_node_run("run_3")
    assert (job.status, job.external_id) == ("cancelled", None)
    active_ids = {job.job_id for job in runtime.state.list_active_jobs(STUDY)}
    assert "job_cancelled" not in active_ids


def test_launch_records_the_submission_or_its_failure(tmp_path, monkeypatch):
    """One routine writes ``submission.yaml`` and an event for tick and trial jobs."""
    runtime = make_runtime(tmp_path, make_graph(make_node("run_trial", "submission")))
    monkeypatch.setattr(runtime.jobs, "submit", _accepting_submission(runtime))
    output_dir = tmp_path / "out"

    job = runtime.jobs.launch(
        job_id="job_1",
        job_type="trial",
        node_name="run_trial",
        command=["true"],
        output_dir=output_dir,
        resources=Resources(gpus=1),
        trial_id="trial_000002",
        node_run_id="run_1",
    )

    assert job.backend == "pbs"
    submission = load_yaml(output_dir / "submission.yaml")
    assert (submission["backend"], submission["job_type"]) == ("pbs", "trial")
    assert submission["command"] == ["true"]
    (event,) = runtime.state.list_events(STUDY)
    payload = json.loads(event["payload_json"])
    assert (event["event_type"], payload["run_id"]) == ("job_submitted", "run_1")

    def failing_submit(**kwargs):
        raise RuntimeError("qsub down")

    monkeypatch.setattr(runtime.jobs, "submit", failing_submit)
    with pytest.raises(RuntimeError, match="qsub down"):
        runtime.jobs.launch(
            job_id="job_2",
            job_type="tick",
            node_name="controller",
            command=["true"],
            output_dir=tmp_path / "tick",
            resources=Resources(),
        )
    error = (tmp_path / "tick" / "submission_error.txt").read_text()
    assert "RuntimeError: qsub down" in error
    event = runtime.state.list_events(STUDY)[-1]
    payload = json.loads(event["payload_json"])
    assert (event["event_type"], payload["job_type"]) == (
        "job_submission_failed",
        "tick",
    )


@pytest.mark.parametrize(
    "node_name, trial_id, expected",
    [
        ("controller", None, "atlas-study-controller"),
        ("run_trial", "trial_000007", "atlas-study-trial-0007"),
        ("run_trial", "custom", "atlas-study-custom"),
    ],
)
def test_build_job_name_uses_the_atlas_prefix(tmp_path, node_name, trial_id, expected):
    """Job names carry the study and either the node or the trial number."""
    runtime = make_runtime(tmp_path, make_graph(make_node("run_trial", "submission")))
    assert runtime.jobs.build_job_name(node_name, trial_id) == expected


def test_parallel_slot_accounting_counts_all_active_trial_jobs(tmp_path, monkeypatch):
    """Custom submission node names still occupy parallel slots."""
    runtime = make_runtime(
        tmp_path,
        make_graph(make_node("train_model", "submission")),
        budget={"max_trials": 5, "max_parallel_trials": 1},
    )
    runtime.state.create_node_run("run_1", STUDY, "train_model", trial_id="trial_001")
    runtime.state.create_node_run("run_2", STUDY, "train_model", trial_id="trial_002")
    runtime.state.create_job(
        make_job("job_1", "running", trial_id="trial_001", node_run_id="run_1")
    )
    submitted = []

    def record_submission(**kwargs):
        submitted.append(kwargs)

    monkeypatch.setattr(runtime.jobs, "launch", record_submission)

    runtime.jobs.submit_pending_trial_nodes()

    assert submitted == []


@pytest.mark.parametrize("tick", [False, True])
def test_reconcile_applies_reported_statuses(tmp_path, monkeypatch, tick):
    """Trial jobs that ended are routed; tick jobs only get their status corrected."""
    graph = make_graph(
        make_node("run_trial", "submission", on={"failure": "debug_trial"}),
        make_node("debug_trial", "submission"),
    )
    runtime = _trial_runtime(tmp_path, graph)
    job_type = "tick" if tick else "trial"
    job = make_job(
        "job_1", "running", job_type=job_type, trial_id="trial_001", node_run_id="run_1"
    )
    same = make_job("job_2", "running", job_type=job_type, external_id="ext_2")
    runtime.state.create_job(job)
    runtime.state.create_job(same)

    def report_statuses(jobs):
        return {"job_1": "failed", "job_2": "running"}

    monkeypatch.setattr(runtime.jobs, "query_statuses", report_statuses)

    if tick:
        runtime.jobs.reconcile_ticks()
    else:
        runtime.jobs.refresh_active()

    assert runtime.state.list_jobs(STUDY)[0].status == "failed"
    events = [event["event_type"] for event in runtime.state.list_events(STUDY)]
    if tick:
        assert events == ["tick_job_state_reconciled"]
        assert runtime.state.get_node_run("run_1")["status"] == "running"
    else:
        assert runtime.state.get_node_run("run_1")["status"] == "failed"
        (pending,) = runtime.state.get_pending_node_runs(STUDY)
        assert pending["node_name"] == "debug_trial"


def test_trial_job_uses_the_study_resources_only(tmp_path, monkeypatch):
    """A trial job is submitted with ``atlas.submission.resources``, nothing else."""
    runtime = make_runtime(
        tmp_path,
        make_graph(make_node("run_trial", "submission", role="trial_run")),
        submission={
            "resources": {"gpus": 1, "cpus": 16, "mem": "64G", "time": "24:00:00"}
        },
    )
    runtime.trial_resources = Resources.from_config(
        runtime.config.atlas.submission.resources
    )
    runtime.state.create_trial(make_trial("trial_001", status="proposed"))
    runtime.state.create_node_run("run_1", STUDY, "run_trial", trial_id="trial_001")
    submitted = []

    def record_submission(**kwargs):
        submitted.append(kwargs)

    monkeypatch.setattr(runtime.jobs, "launch", record_submission)
    runtime.jobs.submit_pending_trial_nodes()

    (request,) = submitted
    assert request["resources"] == Resources(
        gpus=1, cpus=16, mem="64G", time="24:00:00"
    )


def test_attempts_are_counted_at_submission_and_bounded(tmp_path, monkeypatch):
    """A job dying before its worker starts still counts; the limit ends the trial."""
    graph = make_graph(
        make_node(
            "run_trial",
            "submission",
            role="trial_run",
            on={"failure": "run_trial"},  # a graph that always retries
        ),
    )
    runtime = make_runtime(tmp_path, graph, trial={"max_attempts": 3})
    runtime.state.create_trial(make_trial("trial_001", status="proposed"))
    submissions = []

    def dies_before_the_worker(**kwargs):
        submissions.append(kwargs["job_id"])
        runtime.state.create_job(
            make_job(
                kwargs["job_id"],
                "failed",
                trial_id="trial_001",
                node_run_id=kwargs["node_run_id"],
            )
        )

    monkeypatch.setattr(runtime.jobs, "launch", dies_before_the_worker)
    runtime.state.create_node_run("run_1", STUDY, "run_trial", trial_id="trial_001")
    for _ in range(6):
        runtime.jobs.submit_pending_trial_nodes()
        runtime.jobs.refresh_active()  # replays the dead job -> failure -> run_trial

    trial = runtime.state.get_trial("trial_001")
    assert len(submissions) == 3 and trial.attempt_count == 3
    assert trial.status == "failed"
    assert runtime.state.get_pending_node_runs(STUDY) == []
    runs = runtime.state.list_node_runs(STUDY)
    exhausted = [
        run
        for run in runs
        if "attempts_exhausted" in (run["result_payload_json"] or "")
    ]
    assert len(exhausted) == 1 and exhausted[0]["status"] == "failed"
