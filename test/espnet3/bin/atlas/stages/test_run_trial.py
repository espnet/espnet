"""Tests for run_trial: command building and the scheduler's supervision."""

from __future__ import annotations

import subprocess

import pytest

from espnet3.bin.atlas.core import scheduler
from espnet3.bin.atlas.stages.run_trial import RunTrialStage
from test.espnet3.bin.atlas._helpers import FakeScheduler, load_yaml


class FakePopen:
    """Popen stand-in that keeps running for a number of polls."""

    instances: list = []
    codes: dict = {}
    polls = 0

    def __init__(self, argv, **kwargs):
        self.argv = argv
        self.kwargs = kwargs
        self.remaining = FakePopen.polls
        self.returncode = FakePopen.codes.get(len(FakePopen.instances), 0)
        self.terminated = self.killed = False
        FakePopen.instances.append(self)

    def poll(self):
        if self.terminated or self.killed or self.remaining <= 0:
            return self.returncode
        self.remaining -= 1
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return self.returncode


def _no_sleep(seconds):
    """Replace ``time.sleep`` in the supervisor."""


@pytest.fixture
def popen(monkeypatch):
    """Patch the supervisor's Popen and sleep; configure via the class attributes."""
    FakePopen.instances, FakePopen.codes, FakePopen.polls = [], {}, 0
    monkeypatch.setattr(scheduler.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(scheduler.time, "sleep", _no_sleep)
    return FakePopen


def _stages(argv):
    return argv[argv.index("--stages") + 1 : argv.index("--training_config")]


def _trial_context(env, **kwargs):
    """Create a proposed trial and a context ready for ``RunTrialStage``."""
    env.propose({"optimizer.lr": 0.001})
    trial = env.state.get_trial("trial_000001")
    return env.make(trial=trial, node_name="run_trial", **kwargs)


def test_run_trial_runs_train_then_eval_and_marks_completion(env, popen):
    """Run the two command groups, record the attempt and collect outputs."""
    context = _trial_context(env)
    trial_dir = env.trial_dir()
    (trial_dir / "inference").mkdir()
    (trial_dir / "inference" / "metrics.json").write_text('{"wer": 1}')
    csv_dir = trial_dir / "exp" / "csv_logs" / "v0"
    csv_dir.mkdir(parents=True)
    (csv_dir / "metrics.csv").write_text("step,loss\n")

    result = RunTrialStage().run(context)

    assert result.status == "success"
    train, evaluation = popen.instances
    assert train.argv[1:3] == ["run.py", "--stages"]
    assert _stages(train.argv) == ["train"]
    assert _stages(evaluation.argv) == ["infer", "measure"]
    assert "--metrics_config" in train.argv and "--inference_config" in evaluation.argv
    assert train.kwargs["cwd"] == str(env.recipe)
    trial = env.state.get_trial("trial_000001")
    assert (trial.status, trial.attempt_count) == ("completed", 1)
    assert (trial_dir / "metrics.json").read_text() == '{"wer": 1}'
    assert (trial_dir / "training_metrics.csv").is_file()
    script = (trial_dir / "train_eval.sh").read_text()
    assert script.startswith("#!/usr/bin/env bash") and "--stages train" in script
    job = load_yaml(trial_dir / "attempts" / "attempt_000001" / "job.yaml")
    assert len(job["commands"]) == 2
    assert result.artifacts["train_log"].endswith("train.log")


def test_run_trial_reports_the_failed_command_group(env, popen):
    """Stop at the first non-zero exit and name the group in payload and message."""
    popen.codes = {1: 3}
    result = RunTrialStage().run(_trial_context(env))
    assert result.status == "failure"
    assert "Stage 'eval' failed with exit code 3" in result.message
    assert result.payload == {"failed_stage": "eval"}
    assert len(popen.instances) == 2
    assert env.state.get_trial("trial_000001").status == "failed"


def test_run_trial_times_out_a_long_command(env, popen):
    popen.polls = 100
    context = _trial_context(env, atlas={"trial": {"timeout_sec": 0}})
    result = RunTrialStage().run(context)
    assert (result.status, result.payload["failed_stage"]) == ("timeout", "train")
    assert popen.instances[0].terminated
    assert env.state.get_trial("trial_000001").status == "timeout"


def test_run_trial_resumes_from_checkpoint_and_clears_stale_locks(env, popen):
    """Resume training from ``exp/last.ckpt`` and remove leftover shard locks."""
    context = _trial_context(env)
    trial_dir = env.trial_dir()
    (trial_dir / "exp").mkdir()
    (trial_dir / "exp" / "last.ckpt").write_text("ckpt")
    lock = trial_dir / "inference" / "dev" / "split.1" / "lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("")

    result = RunTrialStage().run(context)

    assert result.status == "success"
    resume_config = (
        trial_dir / "attempts" / "attempt_000001" / "resolved_training_config.yaml"
    )
    assert str(resume_config) in popen.instances[0].argv
    assert str(resume_config) in popen.instances[1].argv
    assert "ckpt_path" in resume_config.read_text()
    assert not lock.exists()


def test_run_trial_uses_the_configured_command_template(env, popen):
    atlas = {"trial": {"command_template": ["echo", "{trial_dir}", "{recipe_dir}"]}}
    assert RunTrialStage().run(_trial_context(env, atlas=atlas)).status == "success"
    (only,) = popen.instances
    assert only.argv == ["echo", str(env.trial_dir()), str(env.recipe)]


def test_run_trial_adds_extra_stages_to_the_training_group(env, popen):
    context = _trial_context(env)
    context.current_trial.extra_stages = ["train_tokenizer"]
    RunTrialStage().run(context)
    assert _stages(popen.instances[0].argv) == ["train_tokenizer", "train"]
    assert _stages(popen.instances[1].argv) == ["infer", "measure"]


def test_run_trial_early_stops_on_the_keypoint_decision_and_survives_check_errors(
    env, popen
):
    """Training stops on an early-stop decision; a raising check is ignored."""
    popen.polls = 100

    def stop(trial_id):
        trial = env.state.get_trial(trial_id)
        trial.status = "early_stopped"
        env.state.update_trial(trial)

    stopping = FakeScheduler(on_check=stop, state=env.state)
    result = RunTrialStage().run(_trial_context(env, scheduler=stopping))
    assert result.status == "early_stopped"
    assert popen.instances[0].terminated and len(popen.instances) == 1
    assert env.state.get_trial("trial_000001").status == "early_stopped"

    popen.instances.clear()
    popen.polls = 2

    def boom(trial_id):
        raise RuntimeError("agent down")

    broken = FakeScheduler(on_check=boom)
    context = env.make(
        trial=env.state.get_trial("trial_000001"),
        node_name="run_trial",
        scheduler=broken,
    )
    assert RunTrialStage().run(context).status == "success"
    assert len(broken.checks) >= 1


def test_run_supervised_kills_stubborn_child_and_ignores_late_early_stop(
    tmp_path, monkeypatch
):
    """A stuck child is killed on timeout; a finished child is not early-stopped."""
    killed, waited = [], []

    class Stubborn:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            waited.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["train"], timeout=timeout)
            return -9

        def kill(self):
            killed.append(True)

    def start_stubborn(*args, **kwargs):
        return Stubborn()

    monkeypatch.setattr(scheduler.subprocess, "Popen", start_stubborn)
    monkeypatch.setattr(scheduler.time, "sleep", _no_sleep)
    commands = [("train", tmp_path / "train.log", ["train"])]
    outcome = scheduler.run_supervised(commands, tmp_path, timeout=0.0)
    assert outcome == ("timeout", "train", None)
    assert (killed, waited) == ([True], [30, None])

    class Finishing:
        done = False
        returncode = 0

        def poll(self):
            return 0 if self.done else None

        def terminate(self):
            raise AssertionError("should not terminate a finished process")

    finishing = Finishing()

    def start_finishing(*args, **kwargs):
        return finishing

    monkeypatch.setattr(scheduler.subprocess, "Popen", start_finishing)

    def on_poll(is_running):
        finishing.done = True
        assert not is_running()
        return True

    outcome = scheduler.run_supervised(commands, tmp_path, 60.0, on_poll)
    assert outcome == ("completed", "train", 0)
