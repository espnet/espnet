"""Tests for the packaged graphs, prompts and resource parsing."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import Resources
from espnet3.bin.atlas.resources import load_prompt

GRAPHS = Path(__file__).resolve().parents[5] / "espnet3/bin/atlas/graphs"


@pytest.fixture(scope="module")
def architecture_search():
    """Load the packaged architecture search graph."""
    return load_graph(GRAPHS / "architecture_search.yaml")


def test_architecture_search_routing(architecture_search):
    """Failed implementations never train; exhausted tests and duplicates re-route."""
    route = architecture_search.route
    assert route("implement_code", "success") == "run_tests"
    assert route("implement_code", "failure") == "reflect"
    assert route("run_tests", "max_retries_exceeded") == "reflect"
    assert route("propose_trial", "duplicate") == "propose_trial"


def test_packaged_graph_does_not_override_partition_or_account(architecture_search):
    """Node resources must not clobber the study's partition/account."""
    res = architecture_search.nodes["run_trial"].resources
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
