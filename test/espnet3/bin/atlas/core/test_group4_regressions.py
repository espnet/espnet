"""Regression tests for Group 4: budget, resources, and process control."""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas import command as atlas_command
from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import (
    AgentResponse,
    JobRecord,
    NodeConfig,
    ResearchGraph,
    Resources,
)
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import get_utc_now
from espnet3.bin.atlas.resources import load_prompt
from espnet3.bin.atlas.stages.run_trial import RunTrialStage

REPO_ROOT = Path(__file__).resolve().parents[5]


def test_controller_sleep_is_capped_to_remaining_handoff_time(monkeypatch, tmp_path):
    """#3: Polling sleep must not exceed remaining handoff_after time."""
    slept = []
    submitted = []

    async def fake_sleep(seconds):
        slept.append(seconds)
        clock["now"] += seconds

    clock = {"now": 3000.0}
    monkeypatch.setattr(atlas_command.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(atlas_command.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(
        atlas_command,
        "_ensure_tick_job",
        lambda runtime, resources, exclude_job_id=None: submitted.append(
            exclude_job_id
        ),
    )

    state = StateStore(tmp_path / "study")
    state.create_or_load_study("s1", tmp_path / "study")
    runtime = SimpleNamespace(
        study_dir=tmp_path / "study",
        study_id="s1",
        state=state,
        config=OmegaConf.create({"atlas": {"tick_interval_sec_idle": 600}}),
        logger=SimpleNamespace(info=lambda *a, **k: None),
        tick=lambda: None,
        should_stop=lambda: False,
    )

    asyncio.run(
        atlas_command._run_controller_worker(
            runtime=runtime,
            job_id="tick_1",
            controller_resources=Resources(gpus=0),
            handoff_after=3300.0,
            started=0.0,
            poll_interval=600,
        )
    )

    assert slept == [300.0]
    assert submitted == ["tick_1"]


def test_compute_trial_gpu_hours_multiplies_by_submitted_gpu_count(tmp_path):
    """#6: A 4-GPU job running 30 minutes consumes 2.0 GPU-hours, not 0.5."""
    state = StateStore(tmp_path / "study")
    state.create_or_load_study("s1", tmp_path / "study")
    state.create_node_run("run_1", "s1", "run_trial", trial_id="trial_001")
    start = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(minutes=30)
    state._update_node_run(
        "run_1",
        status="completed",
        started_at=start.isoformat(),
        finished_at=end.isoformat(),
    )
    now = get_utc_now()
    state.create_job(
        JobRecord(
            job_id="job_1",
            study_id="s1",
            trial_id="trial_001",
            node_run_id="run_1",
            backend="slurm",
            external_id="42",
            status="completed",
            command_json="{}",
            resources_json=json.dumps({"gpus": 4, "nodes": 1}),
            workdir=".",
            stdout_path="out.log",
            stderr_path="err.log",
            job_type="trial",
            created_at=now,
            updated_at=now,
        )
    )

    assert state.compute_trial_gpu_hours("s1") == pytest.approx(2.0, abs=1e-4)


def test_parallel_slot_accounting_counts_all_active_trial_jobs(tmp_path, monkeypatch):
    """#13: Custom submission node names still occupy parallel slots."""
    graph = ResearchGraph(
        name="g",
        version=1,
        start="train_model",
        nodes={
            "train_model": NodeConfig(
                name="train_model",
                target="dummy.Train",
                execution="submission",
                resources=None,
            )
        },
    )
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "recipe"
    study_dir.mkdir()
    recipe_dir.mkdir()
    config = OmegaConf.create(
        {
            "atlas": {
                "study_name": "s1",
                "metric": {"name": "wer", "mode": "min"},
                "budget": {"max_trials": 5, "max_parallel_trials": 1},
                "submission": {"resources": {"gpus": 1}},
                "agent": {},
            }
        }
    )
    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    state.create_node_run("run_1", "s1", "train_model", trial_id="trial_001")
    state.create_node_run("run_2", "s1", "train_model", trial_id="trial_002")
    now = get_utc_now()
    state.create_job(
        JobRecord(
            job_id="job_1",
            study_id="s1",
            trial_id="trial_001",
            node_run_id="run_1",
            backend="slurm",
            external_id="100",
            status="running",
            command_json="{}",
            resources_json='{"gpus": 1}',
            workdir=".",
            stdout_path="out.log",
            stderr_path="err.log",
            job_type="trial",
            created_at=now,
            updated_at=now,
        )
    )
    runtime = AtlasGraphRuntime(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        config=config,
        graph=graph,
        state=state,
        agent=SimpleNamespace(
            run=lambda *a, **k: AgentResponse(status="success", message="ok")
        ),
        trial_resources_default=Resources(gpus=1),
    )
    submitted = []
    monkeypatch.setattr(
        runtime, "submit_job", lambda **kw: submitted.append(kw["node_run_id"])
    )

    runtime._submit_pending_trial_nodes()

    assert submitted == []


def test_architecture_search_graph_does_not_override_partition_or_account():
    """#19: Packaged graph must not clobber user partition/account with placeholders."""
    graph = load_graph(REPO_ROOT / "espnet3/bin/atlas/graphs/architecture_search.yaml")
    res = graph.nodes["run_trial"].resources
    assert res is not None
    assert "partition" not in res.extra
    assert "account" not in res.extra
    merged = Resources(
        gpus=1, extra={"partition": "gpuA100", "account": "my-acct"}
    ).merge_with(res)
    assert merged.extra["partition"] == "gpuA100"
    assert merged.extra["account"] == "my-acct"


def test_job_operate_prompt_requires_process_identity_verification():
    """#17: Local job prompt must require verifying process identity."""
    prompt = load_prompt("job_operate", instructions="")
    assert "cmdline" in prompt or "lstart" in prompt
    assert "recycled" in prompt


def test_gpu_monitor_kills_and_reaps_process_on_timeout_and_skips_late_early_stop(
    tmp_path, monkeypatch
):
    """#30 and #12: Timeout kills stubborn child; finished child ignores early_stop."""
    killed = []
    waited = []

    class _StubbornProc:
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

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: _StubbornProc())

    stage = RunTrialStage()
    context = SimpleNamespace(
        recipe_dir=tmp_path,
        current_trial=SimpleNamespace(trial_id="trial_001"),
        scheduler=SimpleNamespace(get_gpu_monitor_interval_sec=lambda: 60),
        logger=SimpleNamespace(warning=lambda *a, **k: None),
        state=None,
    )
    outcome, proc = stage._run_with_gpu_monitor(
        context, ["train"], tmp_path / "train.log", {}, timeout=0.0
    )
    assert outcome == "timeout"
    assert proc is None
    assert killed == [True]
    assert waited == [30, None]

    # #12: When training finishes during keypoint check, return completed.
    class _FinishingProc:
        def __init__(self):
            self.done = False

        def poll(self):
            return 0 if self.done else None

        def terminate(self):
            raise AssertionError("should not terminate finished process")

    finishing = _FinishingProc()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: finishing)

    def fake_keypoint_check(trial_id, is_still_running=None):
        finishing.done = True
        assert is_still_running is not None and not is_still_running()

    context2 = SimpleNamespace(
        recipe_dir=tmp_path,
        current_trial=SimpleNamespace(trial_id="trial_001"),
        scheduler=SimpleNamespace(
            get_gpu_monitor_interval_sec=lambda: 0.0,
            _maybe_check_keypoints=fake_keypoint_check,
        ),
        logger=SimpleNamespace(warning=lambda *a, **k: None),
        state=SimpleNamespace(
            get_trial=lambda tid: SimpleNamespace(status="early_stopped")
        ),
    )
    outcome2, proc2 = stage._run_with_gpu_monitor(
        context2, ["train"], tmp_path / "train2.log", {}, timeout=60.0
    )
    assert outcome2 == "completed"
    assert proc2 is finishing


def test_packaged_atlas_skill_used_outside_checkout(tmp_path):
    """Built-in graphs can load skills without an ancestor .agents directory."""
    from espnet3.bin.atlas.core.scheduler import _find_skill_path

    name = "atlas_hyperparameter_search_research_context"
    builtin = _find_skill_path(tmp_path, name)
    assert builtin.read_text(encoding="utf-8")
    custom = tmp_path / ".agents" / "skills" / name / "SKILL.md"
    custom.parent.mkdir(parents=True)
    custom.write_text("recipe override", encoding="utf-8")
    assert _find_skill_path(tmp_path, name).read_text() == "recipe override"
    with pytest.raises(FileNotFoundError):
        _find_skill_path(tmp_path, "atlas_missing_skill")


def test_packaged_skills_match_checkout_skills():
    """The distributable copies stay in sync with the agent-facing skills."""
    from importlib.resources import files

    skills = REPO_ROOT / ".agents" / "skills"
    packaged = files("espnet3.bin.atlas.resources").joinpath("skills")
    for skill in skills.glob("atlas_*/SKILL.md"):
        resource = packaged.joinpath(skill.parent.name, "SKILL.md")
        assert resource.read_text(encoding="utf-8") == skill.read_text(encoding="utf-8")
