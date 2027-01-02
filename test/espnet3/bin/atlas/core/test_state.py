"""Tests for the CSV-backed ``StateStore``."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from espnet3.bin.atlas.core.state import StateStore, is_better
from test.espnet3.bin.atlas._helpers import STUDY, _job, _trial


@pytest.fixture
def store(tmp_path):
    """Return a state store with the study created."""
    store = StateStore(tmp_path)
    store.create_or_load_study(STUDY, tmp_path)
    return store


def test_round_trips_study_trial_and_nested_values(store, tmp_path):
    """Typed and nested values survive closing and reopening the store."""
    store.set_agent_session_id(STUDY, "thread-1")
    store.mark_agent_context_initialized(STUDY)
    store.set_best_trial(STUDY, "trial_000001")
    trial = _trial(
        config_patch={"model.name": 'テスト, "quoted"', "values": [1, None]},
        rationale="測定",
    )
    store.create_trial(trial)

    reopened = StateStore(tmp_path)
    study = reopened.get_study(STUDY)
    assert (study.agent_session_id, study.current_best_trial_id) == (
        "thread-1",
        "trial_000001",
    )
    assert reopened.is_agent_context_initialized(STUDY) is True
    loaded = reopened.get_trial("trial_000001")
    assert (loaded.config_patch, loaded.rationale, loaded.score) == (
        trial.config_patch,
        "測定",
        None,
    )
    assert reopened.list_studies()[0].study_id == STUDY


def test_updates_trial_and_filters_by_status(store):
    """An updated trial row replaces the old one and is queryable by status."""
    trial = _trial()
    store.create_trial(trial)
    trial.status, trial.score, trial.metrics = "completed", 0.25, {"dev": {"wer": 0.25}}
    store.update_trial(trial)

    assert store.get_trial(trial.trial_id).status == "completed"
    assert store.list_trials(STUDY, status="proposed") == []
    assert store.list_trials(STUDY, status="completed")[0].metrics == trial.metrics


@pytest.mark.parametrize(
    "mode,exclude,expected",
    [
        ("min", None, "trial_000002"),
        ("max", None, "trial_000001"),
        ("min", "trial_000002", "trial_000001"),
        ("min", "trial_000001", "trial_000002"),
    ],
)
def test_best_trial_by_mode_and_exclusion(store, mode, exclude, expected):
    """The best trial follows ``mode`` and can leave one trial out."""
    for trial_id, score in (("trial_000001", 0.5), ("trial_000002", 0.3)):
        store.create_trial(_trial(trial_id, score=score))
    best = store.get_best_trial(STUDY, "wer", mode, exclude_trial_id=exclude)
    assert best.trial_id == expected
    assert store.get_best_trial(STUDY, "cer", mode) is None


def test_best_trial_rejects_modes_other_than_min_and_max(store):
    """``maximize`` must not be silently treated as ``min``."""
    store.create_trial(_trial(score=0.5))
    with pytest.raises(ValueError, match="'min' or 'max'"):
        store.get_best_trial(STUDY, "wer", "maximize")
    with pytest.raises(ValueError, match="'min' or 'max'"):
        is_better(0.1, 0.2, "maximize")


@pytest.mark.parametrize(
    "mode,score,other,expected",
    [
        ("min", 0.3, 0.5, True),
        ("min", 0.5, 0.3, False),
        ("max", 0.5, 0.3, True),
        ("max", "0.3", 0.5, False),
    ],
)
def test_is_better_follows_the_metric_mode(mode, score, other, expected):
    assert is_better(score, other, mode) is expected


def test_last_node_result_returns_the_latest_finished_run(store):
    """The most recently finished run of a node for a trial is returned."""
    from espnet3.bin.atlas.core.models import StageResult

    for run_id, status in (("run-1", "failure"), ("run-2", "success")):
        store.create_node_run(run_id, STUDY, "run_trial", "trial_000001")
        store.begin_node_run(run_id)
        store.finish_node_run(
            run_id, StageResult(status=status, payload={"failed_stage": "eval"})
        )
    result = store.last_node_result(STUDY, "run_trial", "trial_000001")
    assert result.status == "success" and result.payload == {"failed_stage": "eval"}
    assert store.last_node_result(STUDY, "run_trial", "other") is None


def test_tracks_active_jobs_and_node_runs(store, tmp_path):
    """Node run and job transitions are persisted in their tables."""
    store.create_node_run("run-1", STUDY, "run_trial", "trial_000001")
    store.begin_node_run("run-1", pid=321)
    store.create_job(
        _job("job-1", trial_id="trial_000001", node_run_id="run-1", external_id="321")
    )

    assert store.get_node_run("run-1")["local_pid"] == 321
    assert store.get_pending_node_runs(STUDY) == []
    assert store.list_node_runs(STUDY)[0]["status"] == "running"
    assert store.list_active_jobs(STUDY)[0].job_id == "job-1"
    assert store.find_job_by_node_run("run-1").external_id == "321"
    assert store.list_jobs(STUDY, job_type="tick") == []

    store.update_job_status("job-1", "completed")
    assert store.list_active_jobs(STUDY) == []
    store.update_job_status("job-1", "running")
    assert store.list_jobs(STUDY)[0].status == "completed"  # terminal is final


def test_gpu_hours_weight_elapsed_time_by_job_gpu_count(store):
    """GPU-hours cover finished and in-flight runs, times ``gpus * nodes``."""
    start = datetime.now(timezone.utc) - timedelta(hours=2)
    store.create_node_run("run-a", STUDY, "run_trial", "trial-a")
    store._update_node_run(
        "run-a",
        started_at=(start - timedelta(hours=1)).isoformat(),
        finished_at=start.isoformat(),
    )
    store.create_node_run("run-b", STUDY, "run_trial", "trial-b")
    store._update_node_run("run-b", started_at=start.isoformat())
    assert store.compute_trial_gpu_hours(STUDY) == pytest.approx(3.0, abs=0.01)

    store.create_job(
        _job(
            "job-a",
            "completed",
            trial_id="trial-a",
            node_run_id="run-a",
            resources_json=json.dumps({"gpus": 4, "nodes": 1}),
        )
    )
    assert store.compute_trial_gpu_hours(STUDY) == pytest.approx(6.0, abs=0.01)


def test_events_csv_preserves_json_payload(store, tmp_path):
    """Nested event payloads survive CSV quoting."""
    store.append_event(STUDY, "trial_created", {"message": 'a,b "c"', "count": 2})
    with (tmp_path / "state_events.csv").open(newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert json.loads(json.loads(row["payload_json"])) == {
        "message": 'a,b "c"',
        "count": 2,
    }
    assert store.list_events(STUDY)[0]["event_type"] == "trial_created"


def test_reads_cells_larger_than_the_default_csv_limit(store):
    """Large cells raise ``csv.field_size_limit`` instead of failing."""
    old_limit = csv.field_size_limit()
    csv.field_size_limit(131072)
    try:
        store.create_trial(_trial(rationale="x" * 200_000))
        assert len(store.get_trial("trial_000001").rationale) == 200_000
    finally:
        csv.field_size_limit(old_limit)


def test_claim_pending_node_run_is_atomic(tmp_path):
    """Only one controller can claim a pending node run."""
    state = StateStore(tmp_path)
    state.create_node_run("run", STUDY, "node", None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(state.claim_pending_node_run, ["run", "run"]))
    assert sorted(outcomes) == [False, True]
    assert state.get_node_run("run")["status"] == "running"
    assert state.claim_pending_node_run("unknown") is False
