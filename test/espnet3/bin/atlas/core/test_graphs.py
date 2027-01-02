"""Tests for the packaged graph, prompts and resource parsing."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import Resources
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


def test_packaged_graph_does_not_override_partition_or_account(hyperparameter_search):
    """Node resources must not clobber the study's partition/account."""
    res = hyperparameter_search.nodes["run_trial"].resources
    assert res is not None and not {"partition", "account"} & set(res.extra)
    merged = Resources(
        gpus=1, extra={"partition": "gpuA100", "account": "my-acct"}
    ).merge_with(res)
    assert (merged.extra["partition"], merged.extra["account"]) == (
        "gpuA100",
        "my-acct",
    )


def test_job_operate_prompt_requires_process_identity_verification():
    prompt = load_prompt("job_operate", instructions="")
    assert ("cmdline" in prompt or "lstart" in prompt) and "recycled" in prompt


def test_resources_from_config_converts_nested_omegaconf_to_plain_containers():
    """Nested OmegaConf values in ``Resources.extra`` must be JSON-serializable."""
    res = Resources.from_config(
        OmegaConf.create(
            {
                "gpus": 2,
                "cpus": 4,
                "extra": {"env": {"CUDA_VISIBLE_DEVICES": "0,1"}, "flags": ["--fast"]},
                "directives": ["#PBS -l walltime=01:00:00"],
            }
        )
    )
    assert (res.gpus, res.cpus) == (2, 4)
    assert type(res.extra["env"]) is dict and type(res.extra["directives"]) is list
    assert json.loads(json.dumps(asdict(res)))["extra"]["env"] == {
        "CUDA_VISIBLE_DEVICES": "0,1"
    }
