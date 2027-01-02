"""Tests for ``espnet3.bin.atlas.worker``."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from espnet3.bin.atlas import worker


class FakeRuntime:
    """Record the worker-node call and return a result with a fixed status."""

    def __init__(self, status):
        self.status = status
        self.calls = []

    @classmethod
    def load(cls, study_dir, recipe_dir):
        return cls.instance

    def run_worker_node(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(status=self.status)


@pytest.mark.parametrize(
    "status, code", [("success", 0), ("terminal", 0), ("failure", 1), ("timeout", 1)]
)
def test_main_runs_the_node_and_maps_status_to_exit_code(
    tmp_path, monkeypatch, status, code
):
    """The worker only parses arguments; the runtime picks how the node runs."""
    FakeRuntime.instance = FakeRuntime(status)
    monkeypatch.setattr(worker, "AtlasGraphRuntime", FakeRuntime)
    argv = ["worker", "--study-dir", str(tmp_path), "--recipe-dir", str(tmp_path)]
    argv += ["--node", "n", "--run-id", "run_1", "--trial-id", "t1"]
    monkeypatch.setattr(sys, "argv", argv)

    assert worker.main() == code

    (kwargs,) = FakeRuntime.instance.calls
    assert kwargs == {
        "node_name": "n",
        "run_id": "run_1",
        "trial_id": "t1",
        "attempt_id": "attempt_000000",
    }


def test_main_requires_study_arguments(monkeypatch):
    """Exit with a usage error when required arguments are missing."""
    monkeypatch.setattr(sys, "argv", ["worker"])
    with pytest.raises(SystemExit):
        worker.main()
