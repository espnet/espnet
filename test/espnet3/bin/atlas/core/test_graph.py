"""Tests for graph loading, the packaged graph, resources and config helpers."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Event

import pytest
from filelock import FileLock
from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import Resources
from espnet3.bin.atlas.core.reports import sync_trials_csv
from espnet3.bin.atlas.core.utils import save_yaml, split_patch_by_search_space
from espnet3.bin.atlas.resources import load_prompt
from test.espnet3.bin.atlas._helpers import packaged_graph


@pytest.fixture(scope="module")
def hyperparameter_search():
    """Load the packaged hyperparameter search graph."""
    return packaged_graph()


def test_hyperparameter_search_routing(hyperparameter_search):
    """Duplicates re-propose, failures debug, exhausted debugging reflects."""
    route = hyperparameter_search.route
    assert route("propose_trial", "duplicate") == "propose_trial"
    assert route("run_trial", "failure") == "debug_trial"
    assert route("debug_trial", "continue") == "reflect"
    assert route("check_budget", "done") == "select_best"
    assert route("analyze", "terminal") is None


def test_skill_nodes_take_their_schemas_from_the_packaged_files(hyperparameter_search):
    """``schema:`` merges the packaged JSON schema's properties into the node."""
    propose = hyperparameter_search.nodes["propose_trial"]
    assert {"config_patches", "rationale", "extra_stages"} <= set(propose.output_schema)
    assert set(propose.trial_update_keys) <= set(propose.output_schema)
    debug = hyperparameter_search.nodes["debug_trial"]
    assert {"root_cause", "should_retry"} <= set(debug.output_schema)
    assert debug.allowed_actions == ["file_write", "pixi_add"]


def test_graph_routes_allow_forward_reference_and_reject_missing(tmp_path, monkeypatch):
    def skip_import(*args, **kwargs):
        return None

    monkeypatch.setattr("espnet3.bin.atlas.core.graph.load_stage_class", skip_import)
    path = tmp_path / "graph.yaml"
    path.write_text(
        "start: first\nnodes:\n  first:\n    target: a.B\n"
        "    'on':\n      success: second\n  second:\n    target: a.B\n"
    )
    assert load_graph(path).route("first", "success") == "second"
    path.write_text(path.read_text().replace("success: second", "success: missing"))
    with pytest.raises(AtlasError, match="undefined node 'missing'"):
        load_graph(path)
    path.write_text("start: first\nnodes:\n  first: invalid\n")
    with pytest.raises(AtlasError, match="Node 'first' must be a mapping"):
        load_graph(path)


def test_resources_merge_keeps_study_values_and_plain_extra(hyperparameter_search):
    """Node resources keep the study's partition/account; extra is plain data."""
    node_resources = hyperparameter_search.nodes["run_trial"].resources
    assert node_resources is not None
    assert not {"partition", "account"} & set(node_resources.extra)
    study = Resources(gpus=1, extra={"partition": "gpuA100", "account": "my-acct"})
    merged = study.merge_with(node_resources)
    assert (merged.extra["partition"], merged.extra["account"]) == (
        "gpuA100",
        "my-acct",
    )
    assert merged.cpus == node_resources.cpus and merged.gpus == 1
    assert study.merge_with(None) == study

    parsed = Resources.from_config(
        OmegaConf.create(
            {
                "gpus": 2,
                "cpus": 4,
                "extra": {"env": {"CUDA_VISIBLE_DEVICES": "0,1"}, "flags": ["--fast"]},
                "directives": ["#PBS -l walltime=01:00:00"],
            }
        )
    )
    assert (parsed.gpus, parsed.cpus) == (2, 4)
    assert type(parsed.extra["env"]) is dict
    assert type(parsed.extra["directives"]) is list
    assert json.loads(json.dumps(asdict(parsed)))["extra"]["env"] == {
        "CUDA_VISIBLE_DEVICES": "0,1"
    }


def test_job_operate_prompt_requires_process_identity_verification():
    prompt = load_prompt("job_operate", instructions="")
    assert ("cmdline" in prompt or "lstart" in prompt) and "recycled" in prompt


def test_save_yaml_respects_resolve(tmp_path):
    config = OmegaConf.create({"a": 1, "b": "${a}"})
    path = tmp_path / "config.yaml"
    save_yaml(path, config, resolve=False)
    assert "${a}" in path.read_text()
    save_yaml(path, config, resolve=True)
    assert "${a}" not in path.read_text()


@pytest.mark.parametrize(
    "patch,search_space,kept,removed",
    [
        (
            {"optimizer.lr": 1, "trainer.max_epochs": 2},
            {"allowed_keys": ["optimizer.*"]},
            {"optimizer.lr": 1},
            ["trainer.max_epochs"],
        ),
        (
            {"trainer[max_epochs]": 50, "optimizer['lr']": 1e-3},
            OmegaConf.create(
                {"allowed_keys": [], "denied_keys": ["trainer.max_epochs"]}
            ),
            {"optimizer.lr": 1e-3},
            ["trainer[max_epochs]"],
        ),
    ],
)
def test_split_patch_by_search_space(patch, search_space, kept, removed):
    """Allowed/denied rules apply; bracket notation is normalized to dotted keys."""
    assert split_patch_by_search_space(patch, search_space) == (kept, removed)


def test_report_snapshot_waits_for_publication_lock(tmp_path):
    """A competing refresh cannot read a stale snapshot before publication."""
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
