"""Tests for cli."""

from __future__ import annotations

import stat
import sys

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.agents.cli import CliAgent, build_agent_config, render_prompt
from espnet3.bin.atlas.core.models import AgentRequest
from espnet3.bin.atlas.resources import load_schema


def _request(**changes):
    values = dict(
        task="t",
        objective="do it",
        knowledge="",
        repo_context="",
        trial_history_csv="",
        latest_metrics={},
        context_files={},
        allowed_actions=["read_only"],
        output_schema={},
    )
    values.update(changes)
    return AgentRequest(**values)


def _fake_claude(tmp_path, reply):
    """A stand-in ``claude`` that prints a result event carrying ``reply``."""
    script = tmp_path / "fake_claude.py"
    script.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "prompt = sys.stdin.read()\n"
        "assert 'do it' in prompt\n"
        "assert '--json-schema' in sys.argv\n"
        "print(json.dumps({'type': 'result', 'session_id': 's1', 'structured_output': "
        + repr(reply)
        + "}))\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _fake_claude_with_descendant(tmp_path, pid_path):
    """A fake CLI that spawns a long-lived descendant and then stalls.

    The descendant writes its own pid to ``pid_path`` and sleeps far past
    the test's timeout; the parent itself also sleeps past the timeout, so
    the CLI call times out while the descendant is still alive. Both
    processes inherit the new session/process group started for the CLI
    process, so killing that whole group (not just the direct child)
    should also reap the descendant.
    """
    script = tmp_path / "fake_claude_stall.py"
    script.write_text(
        "#!" + sys.executable + "\n"
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([\n"
        "    sys.executable, '-c',\n"
        "    'import os, time, sys\\n'\n"
        "    'open(sys.argv[1], \"w\").write(str(os.getpid()))\\n'\n"
        "    'time.sleep(60)',\n"
        "    " + repr(str(pid_path)) + ",\n"
        "])\n"
        "sys.stdin.read()\n"
        "time.sleep(60)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_timeout_kills_the_whole_process_group_not_just_the_cli(tmp_path):
    """A timed-out call must not leave descendant tool processes running."""
    import os
    import time

    pid_path = tmp_path / "child.pid"
    script = _fake_claude_with_descendant(tmp_path, pid_path)
    agent = CliAgent(
        {
            "provider": "claude",
            "claude": {"executable": str(script)},
            "timeout_sec": 0.5,
        },
        recipe_dir=tmp_path,
    )

    response = agent.run(_request(), artifact_dir=tmp_path / "artifacts")

    assert response.status == "failure"
    assert "timed out" in response.message

    deadline = time.monotonic() + 5
    child_pid = None
    while time.monotonic() < deadline:
        if pid_path.exists():
            child_pid = int(pid_path.read_text())
            break
        time.sleep(0.05)
    assert child_pid is not None, "descendant never started"

    deadline = time.monotonic() + 5
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert not alive, "descendant process survived the timeout"


def test_validate_output_accepts_a_conforming_reply():
    CliAgent._validate_output(
        {"should_stop": False, "reason": "still improving", "key_metrics": []},
        load_schema("early_stop"),
    )


@pytest.mark.parametrize(
    "reply, fragment",
    [
        ({"should_stop": "no", "reason": "r", "key_metrics": []}, "should_stop"),
        ({"should_stop": True, "reason": "", "key_metrics": []}, "reason"),
        ({"should_stop": True, "reason": "r"}, "key_metrics"),
    ],
)
def test_validate_output_names_the_failing_field(reply, fragment):
    with pytest.raises(ValueError, match=fragment):
        CliAgent._validate_output(reply, load_schema("early_stop"))


def test_propose_schema_has_no_top_level_combinators():
    # The Claude API rejects oneOf/allOf/anyOf at the top level of a schema.
    schema = load_schema("propose")

    assert not {"oneOf", "allOf", "anyOf"} & set(schema)
    with pytest.raises(ValueError, match="config_patch"):
        CliAgent._validate_output(
            {
                "rationale": "r",
                "config_patch": [{"key": "optimizer.lr", "value": 0.1}],
                "expected_effect": "e",
                "risk": "k",
                "extra_stages": [],
            },
            schema,
        )


def test_validate_output_without_a_schema_accepts_anything():
    CliAgent._validate_output({"anything": 1}, {})


def test_build_agent_config_fills_defaults_and_keeps_overrides():
    config = build_agent_config(
        {"provider": "codex", "codex": {"model": "local", "args": ["--full-auto"]}}
    )

    assert config.codex.model == "local"
    assert config.codex.sandbox == "workspace-write"
    assert config.codex.args == ["--full-auto"]
    assert config.claude.permission_mode == "auto"


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="provider must be one of"):
        build_agent_config({"provider": "vibe"})


def test_render_prompt_shows_the_schema():
    prompt = render_prompt(_request(output_schema={"type": "object"}))

    assert prompt.startswith("Task: t\n\nFollow the requested output shape exactly.")
    assert '"type": "object"' in prompt


def test_cli_agent_returns_the_schema_constrained_reply(tmp_path):
    from espnet3.bin.atlas.resources import load_schema

    reply = {"should_stop": False, "reason": "ok", "key_metrics": []}
    agent = CliAgent(
        {
            "provider": "claude",
            "claude": {"executable": str(_fake_claude(tmp_path, reply))},
        },
        recipe_dir=tmp_path,
    )

    response = agent.run(
        _request(output_schema=load_schema("early_stop")),
        artifact_dir=tmp_path / "artifacts",
    )

    assert response.status == "success"
    assert response.structured == reply
    assert response.thread_id == "s1"
    assert (tmp_path / "artifacts" / "agent_schema.json").is_file()


def test_cli_agent_fails_a_reply_that_violates_the_schema(tmp_path):
    from espnet3.bin.atlas.resources import load_schema

    reply = {"should_stop": "maybe", "reason": "ok", "key_metrics": []}
    agent = CliAgent(
        {
            "provider": "claude",
            "claude": {"executable": str(_fake_claude(tmp_path, reply))},
        },
        recipe_dir=tmp_path,
    )

    response = agent.run(
        _request(output_schema=load_schema("early_stop")),
        artifact_dir=tmp_path / "artifacts",
    )

    assert response.status == "failure"
    assert "should_stop" in response.message
    assert "parse_error" in response.artifacts


def test_cli_agent_reports_a_missing_executable(tmp_path):
    agent = CliAgent(
        {"provider": "claude", "claude": {"executable": "no-such-agent-cli"}},
        recipe_dir=tmp_path,
    )

    response = agent.run(_request(), artifact_dir=tmp_path / "artifacts")

    assert response.status == "failure"
    assert "no-such-agent-cli" in response.message


def test_agent_config_selects_provider_and_preserves_cli_options():
    """Parse provider-specific CLI settings without losing local-model options."""
    config = build_agent_config(
        {
            "provider": "codex",
            "codex": {
                "model": "shogun-worker",
                "config": {"model_provider": "vllm", "web_search": "live"},
                "args": ["--full-auto"],
            },
            "env": {"OPENAI_API_KEY": "local-key"},
        }
    )

    assert config.provider == "codex"
    assert config.codex.model == "shogun-worker"
    assert config.codex.config["model_provider"] == "vllm"
    assert config.codex.config["web_search"] == "live"
    assert config.codex.args == ["--full-auto"]
    assert config.env == {"OPENAI_API_KEY": "local-key"}


@pytest.mark.parametrize("provider", ["", "openai"])
def test_agent_config_rejects_unsupported_provider(provider):
    """Reject missing or unsupported agent selections with a clear error."""
    with pytest.raises(ValueError, match="provider must be one of 'codex', 'claude'"):
        build_agent_config({"provider": provider})


def test_agent_config_accepts_claude_options():
    """Parse Claude-specific options and normalize list values."""
    config = build_agent_config(
        OmegaConf.create(
            {
                "provider": "claude",
                "claude": {
                    "model": "sonnet",
                    "allowed_tools": ["Read", "Bash"],
                    "max_turns": 5,
                },
            }
        )
    )
    assert config.provider == "claude"
    assert config.claude.model == "sonnet"
    assert config.claude.allowed_tools == ["Read", "Bash"]
    assert config.claude.max_turns == 5
    assert build_agent_config({"provider": "Claude"}).provider == "claude"


def test_study_session_preserves_task_repo_context(tmp_path):
    """StudySessionAgentClient must keep task-specific repo_context intact."""
    from espnet3.bin.atlas.agents.session import StudySessionAgentClient
    from espnet3.bin.atlas.core.models import AgentRequest, AgentResponse
    from espnet3.bin.atlas.core.state import StateStore

    study_dir = tmp_path / "study"
    study_dir.mkdir()
    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)

    seen = []

    class _FakeDelegate:
        def run(self, request, artifact_dir=None):
            seen.append(request)
            return AgentResponse(
                status="success", content={}, message="ok", thread_id="t1"
            )

    client = StudySessionAgentClient(
        delegate=_FakeDelegate(),
        state=state,
        study_id="s1",
        study_dir=study_dir,
        recipe_dir=tmp_path,
    )
    req = AgentRequest(
        task="implement_code",
        objective="obj",
        knowledge="k",
        repo_context="Edit src/model.py to add layer norm.",
        trial_history_csv="t",
        latest_metrics={},
        context_files=[],
        allowed_actions=[],
        output_schema={},
    )
    resp = client.run(req)
    assert resp.status == "success"
    assert len(seen) == 1
    assert seen[0].repo_context == "Edit src/model.py to add layer norm."
    assert seen[0].knowledge == ""
    assert seen[0].trial_history_csv == ""


def test_relative_artifacts_and_failed_reply_are_archived(tmp_path, monkeypatch):
    """Use absolute paths for child processes and retain failed parsed output."""
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    script = _fake_claude(tmp_path, {"should_stop": False})
    script.write_text(script.read_text() + "sys.exit(1)\n")
    monkeypatch.chdir(tmp_path)
    agent = CliAgent(
        {"provider": "claude", "claude": {"executable": str(script)}},
        recipe_dir=recipe,
    )
    response = agent.run(
        _request(output_schema={"type": "object"}), artifact_dir="artifacts"
    )
    assert response.status == "failure"
    assert '"should_stop"' in (tmp_path / "artifacts" / "agent_output.txt").read_text()
    archived = tmp_path / "artifacts" / "agent_calls"
    assert '"should_stop"' in next(archived.glob("*/agent_output.txt")).read_text()


def test_stop_blocks_submissions_but_not_status_queries(tmp_path):
    """STOP is checked under the session lock without blocking job queries."""
    from espnet3.bin.atlas.agents.session import StudySessionAgentClient
    from espnet3.bin.atlas.core import SubmissionCancelledError
    from espnet3.bin.atlas.core.models import AgentResponse
    from espnet3.bin.atlas.core.state import StateStore

    study = tmp_path / "study"
    study.mkdir()
    state = StateStore(study)
    state.create_or_load_study("s1", study)
    seen = []

    class Delegate:
        def run(self, request, artifact_dir=None):
            seen.append(request.task)
            return AgentResponse(status="success", content="{}", message="ok")

    client = StudySessionAgentClient(Delegate(), state, "s1", study, tmp_path)
    (study / "STOP").write_text("stop")
    with pytest.raises(SubmissionCancelledError):
        client.run(_request(task="job_submit"))
    assert client.run(_request(task="job_status")).status == "success"
    assert seen == ["job_status"]
