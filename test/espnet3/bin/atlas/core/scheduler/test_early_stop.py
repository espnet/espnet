"""Tests for the early-stop monitor: when the agent is asked and what follows."""

from __future__ import annotations

import json

import pytest

from espnet3.bin.atlas.core.models import AgentResponse
from test.espnet3.bin.atlas._helpers import (
    make_graph,
    make_node,
    make_runtime,
    make_trial,
)


class DecidingAgent:
    """Agent answering every early-stop request with one fixed decision."""

    def __init__(self, should_stop=False):
        self.should_stop = should_stop
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append(request)
        return AgentResponse(
            status="success",
            message="ok",
            content="",
            structured={
                "should_stop": self.should_stop,
                "reason": "loss diverges",
                "key_metrics": [{"key": "loss", "value": 9.0}],
            },
        )


def _running_trial(tmp_path, agent, every=2, epoch=None):
    """Build a runtime with one running trial at ``epoch``; return trial pieces."""
    runtime = make_runtime(
        tmp_path,
        make_graph(make_node("run_trial", "submission", role="trial_run")),
        agent=agent,
        early_stopping={"check_every_epochs": every},
    )
    runtime.state.create_trial(make_trial("trial_001", status="running"))
    trial_dir = runtime.files.trial("trial_001")
    if epoch is not None:
        csv_dir = trial_dir / "exp" / "csv_logs" / "version_0"
        csv_dir.mkdir(parents=True)
        rows = "epoch,step,loss\n" + "".join(
            f"{e},{e * 10},1\n" for e in range(epoch + 1)
        )
        (csv_dir / "metrics.csv").write_text(rows)
    return runtime, runtime.state.get_trial("trial_001"), trial_dir


def _still_running():
    return True


def test_disabled_or_not_yet_due_never_asks(tmp_path):
    """``check_every_epochs: 0``, too few epochs since the last check, or no epoch."""
    agent = DecidingAgent()
    runtime, trial, trial_dir = _running_trial(tmp_path, agent, every=0, epoch=4)
    runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
    runtime, trial, trial_dir = _running_trial(tmp_path / "b", agent, every=5, epoch=3)
    runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
    runtime, trial, trial_dir = _running_trial(tmp_path / "c", agent, every=2)
    runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
    assert agent.requests == []


def test_asks_once_per_due_epoch_and_records_it(tmp_path):
    agent = DecidingAgent(should_stop=False)
    runtime, trial, trial_dir = _running_trial(tmp_path, agent, every=2, epoch=4)
    runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
    runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
    assert len(agent.requests) == 1
    assert agent.requests[0].task == "early_stop"
    assert "epoch 4" in agent.requests[0].context_files["early_stop_instructions"]
    assert json.loads(trial_dir.early_stop_checked.read_text()) == 4
    decision = json.loads((trial_dir.early_stop_check(4) / "decision.json").read_text())
    assert decision["key_metrics"] == {"loss": 9.0}
    assert runtime.state.get_trial("trial_001").status == "running"


def test_stop_decision_marks_the_trial_and_requests_the_stop(tmp_path):
    agent = DecidingAgent(should_stop=True)
    runtime, trial, trial_dir = _running_trial(tmp_path, agent, every=2, epoch=2)
    runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
    assert runtime.state.get_trial("trial_001").status == "early_stopped"
    assert trial_dir.early_stop_request.read_text() == "loss diverges"
    assert "loss diverges" in trial_dir.early_stop_note.read_text()


@pytest.mark.parametrize("finished", [True, False])
def test_decision_is_discarded_once_training_finished(tmp_path, finished):
    """A stop decided after training ended must not mark the trial stopped."""
    agent = DecidingAgent(should_stop=True)
    runtime, trial, trial_dir = _running_trial(tmp_path, agent, every=2, epoch=2)

    def still_running():
        return not finished

    runtime.early_stop.check_early_stop(trial, trial_dir, still_running)
    status = runtime.state.get_trial("trial_001").status
    assert status == ("running" if finished else "early_stopped")
    assert trial_dir.early_stop_request.exists() is not finished


def test_asks_when_enough_epochs_passed_since_the_last_check(tmp_path):
    """Slow polling must not skip checks: 3-minute epochs, 10-minute polls."""
    agent = DecidingAgent(should_stop=False)
    runtime, trial, trial_dir = _running_trial(tmp_path, agent, every=5)
    csv_dir = trial_dir / "exp" / "csv_logs" / "version_0"
    csv_dir.mkdir(parents=True)
    asked_at = []
    # Epoch seen at each 600 s poll with 180 s epochs: 3, 6, 10, 13, 16, 20.
    for epoch in (3, 6, 10, 13, 16, 20):
        rows = "epoch,step,loss\n" + "".join(f"{e},{e},1\n" for e in range(epoch + 1))
        (csv_dir / "metrics.csv").write_text(rows)
        before = len(agent.requests)
        runtime.early_stop.check_early_stop(trial, trial_dir, _still_running)
        if len(agent.requests) > before:
            asked_at.append(epoch)
    assert asked_at == [6, 13, 20]
    assert json.loads(trial_dir.early_stop_checked.read_text()) == 20
