"""Regression coverage for graph validation and config serialization."""

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import AtlasError
from espnet3.bin.atlas.core.utils import save_yaml, split_patch_by_search_space


def test_graph_routes_allow_forward_reference_and_reject_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "espnet3.bin.atlas.core.graph.load_stage_class", lambda *a, **k: None
    )
    path = tmp_path / "graph.yaml"
    path.write_text(
        "start: first\nnodes:\n  first:\n    target: a.B\n"
        "    'on':\n      success: second\n  second:\n    target: a.B\n"
    )
    assert load_graph(path).route("first", "success") == "second"
    path.write_text(path.read_text().replace("success: second", "success: missing"))
    with pytest.raises(AtlasError, match="undefined node 'missing'"):
        load_graph(path)


def test_invalid_node_type_reports_error(tmp_path):
    path = tmp_path / "graph.yaml"
    path.write_text("start: first\nnodes:\n  first: invalid\n")
    with pytest.raises(AtlasError, match="Node 'first' must be a mapping"):
        load_graph(path)


def test_save_yaml_respects_resolve(tmp_path):
    cfg = OmegaConf.create({"a": 1, "b": "${a}"})
    path = tmp_path / "config.yaml"
    save_yaml(path, cfg, resolve=False)
    assert "${a}" in path.read_text()
    save_yaml(path, cfg, resolve=True)
    assert "${a}" not in path.read_text()


def test_search_space_mapping_rules():
    patch = {"optimizer.lr": 1, "trainer.max_epochs": 2}
    kept, removed = split_patch_by_search_space(
        patch, {"allowed_keys": ["optimizer.*"]}
    )
    assert kept == {"optimizer.lr": 1}
    assert removed == ["trainer.max_epochs"]


def test_report_snapshot_waits_for_publication_lock(tmp_path):
    """A competing refresh cannot read a stale snapshot before publication."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from filelock import FileLock

    from espnet3.bin.atlas.core.reports import sync_trials_csv

    entered = Event()

    class State:
        def list_trials(self, study_id):
            entered.set()
            return []

    with ThreadPoolExecutor() as pool:
        with FileLock(tmp_path / ".trials-report.lock"):
            future = pool.submit(sync_trials_csv, State(), tmp_path, "study")
            assert not entered.wait(0.2)
        future.result(timeout=5)
    assert entered.is_set()
    assert (tmp_path / "trials.csv").is_file()


def test_job_lookup_breaks_timestamp_ties_by_insertion_order(tmp_path):
    """The later job wins even when both were created in the same second."""
    from dataclasses import replace

    from espnet3.bin.atlas.core.models import JobRecord
    from espnet3.bin.atlas.core.state import StateStore

    job = JobRecord(
        job_id="first",
        study_id="study",
        trial_id=None,
        node_run_id="run",
        backend="local",
        external_id=None,
        status="pending",
        command_json="[]",
        resources_json=None,
        workdir=None,
        stdout_path=None,
        stderr_path=None,
        job_type="node",
        created_at="2026-01-01",
        updated_at="2026-01-01",
    )
    state = StateStore(tmp_path)
    state.create_job(job)
    state.create_job(replace(job, job_id="second"))
    assert state.find_job_by_node_run("run").job_id == "second"
    assert state.find_job_by_node_run("unknown") is None


def test_split_patch_normalizes_bracket_notation():
    from omegaconf import OmegaConf

    from espnet3.bin.atlas.core.utils import split_patch_by_search_space

    space = OmegaConf.create(
        {"allowed_keys": [], "denied_keys": ["trainer.max_epochs"]}
    )
    kept, removed = split_patch_by_search_space(
        {"trainer[max_epochs]": 50, "optimizer['lr']": 1e-3}, space
    )
    assert kept == {"optimizer.lr": 1e-3} and removed == ["trainer[max_epochs]"]
