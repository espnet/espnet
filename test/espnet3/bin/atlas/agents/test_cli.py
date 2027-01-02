"""Tests for the agent CLI wrapper, its config and the study session client."""

from __future__ import annotations

import os
import stat
import sys
import time

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.agents.cli import CliAgent, build_agent_config, render_prompt
from espnet3.bin.atlas.agents.session import StudySessionAgentClient
from espnet3.bin.atlas.core import SubmissionCancelledError
from espnet3.bin.atlas.core.models import AgentRequest, AgentResponse
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.resources import load_schema

EARLY_STOP_REPLY = {"should_stop": False, "reason": "ok", "key_metrics": []}


def _request(**changes):
    values = dict(task="t", objective="do it", allowed_actions=["read_only"])
    values.update(changes)
    return AgentRequest(**values)


def _write_script(path, body):
    """Write an executable Python script whose first line runs the test interpreter."""
    path.write_text("#!" + sys.executable + "\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _fake_claude(tmp_path, reply):
    """A stand-in ``claude`` that prints a result event carrying ``reply``."""
    return _write_script(
        tmp_path / "fake_claude.py",
        "import json, sys\n"
        "prompt = sys.stdin.read()\n"
        "assert 'do it' in prompt\n"
        "assert '--json-schema' in sys.argv\n"
        "print(json.dumps({'type': 'result', 'session_id': 's1', "
        "'structured_output': " + repr(reply) + "}))\n",
    )


def _claude_agent(tmp_path, executable):
    return CliAgent(
        {"backend": "claude", "claude": {"executable": str(executable)}},
        recipe_dir=tmp_path,
    )


def test_timeout_kills_the_whole_process_group_not_just_the_cli(tmp_path):
    """A timed-out call must not leave descendant tool processes running."""
    pid_path = tmp_path / "child.pid"
    # The fake CLI spawns a descendant that records its pid, waits until that
    # file exists (so the timeout cannot fire before the descendant is alive),
    # then both stall; killing the CLI's process group must reap both.
    script = _write_script(
        tmp_path / "fake_claude_stall.py",
        "import os, subprocess, sys, time\n"
        "pid_path = " + repr(str(pid_path)) + "\n"
        "child = subprocess.Popen([\n"
        "    sys.executable, '-c',\n"
        "    'import os, time, sys\\n'\n"
        "    'open(sys.argv[1], \"w\").write(str(os.getpid()))\\n'\n"
        "    'time.sleep(60)',\n"
        "    pid_path,\n"
        "])\n"
        "while not os.path.exists(pid_path):\n"
        "    time.sleep(0.01)\n"
        "sys.stdin.read()\n"
        "time.sleep(60)\n",
    )
    agent = CliAgent(
        {
            "backend": "claude",
            "claude": {"executable": str(script)},
            "timeout_sec": 5,
            "retries": 0,
        },
        recipe_dir=tmp_path,
    )

    response = agent.run(_request(), artifact_dir=tmp_path / "artifacts")

    assert response.status == "failure" and "timed out" in response.message
    assert pid_path.exists(), "descendant never started"
    child_pid = int(pid_path.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail("descendant process survived the timeout")


def test_run_retries_a_failed_call_with_backoff_but_not_a_schema_violation(tmp_path):
    """Failures are retried ``retries`` times, 1/2/4 s apart; bad replies are not."""
    sleeps = []
    responses = []

    def fake_invoke(request, artifact_dir):
        return responses.pop(0)

    agent = _claude_agent(tmp_path, "unused")
    agent.config.retries = 3
    agent.sleep = sleeps.append
    agent.invoke = fake_invoke

    def failed(**artifacts):
        return AgentResponse(
            status="failure", message="down", content="", artifacts=artifacts
        )

    responses[:] = [failed(), failed(), AgentResponse("success", "ok", "{}")]
    assert agent.run(_request(), artifact_dir=tmp_path).status == "success"
    assert sleeps == [1, 2]

    responses[:] = [failed()] * 4
    sleeps.clear()
    assert agent.run(_request(), artifact_dir=tmp_path).status == "failure"
    assert sleeps == [1, 2, 4] and responses == []

    responses[:] = [failed(parse_error="x"), failed()]
    sleeps.clear()
    assert agent.run(_request(), artifact_dir=tmp_path).status == "failure"
    assert sleeps == [] and len(responses) == 1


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


def test_validate_output_accepts_conforming_replies_and_has_no_combinators():
    CliAgent._validate_output(EARLY_STOP_REPLY, load_schema("early_stop"))
    CliAgent._validate_output({"anything": 1}, {})
    # The Claude API rejects oneOf/allOf/anyOf at the top level of a schema.
    schema = load_schema("propose")
    assert not {"oneOf", "allOf", "anyOf"} & set(schema)
    wrong_key = {
        "rationale": "r",
        "config_patch": [{"key": "optimizer.lr", "value": 0.1}],
        "expected_effect": "e",
        "risk": "k",
        "extra_stages": [],
    }
    with pytest.raises(ValueError, match="config_patch"):
        CliAgent._validate_output(wrong_key, schema)


def test_build_agent_config_fills_defaults_and_keeps_backend_options():
    codex = build_agent_config(
        {
            "backend": "codex",
            "codex": {
                "model": "shogun-worker",
                "config": {"model_provider": "vllm", "web_search": "live"},
                "args": ["--full-auto"],
            },
            "env": {"OPENAI_API_KEY": "local-key"},
        }
    )
    assert codex.backend == "codex"
    assert codex.codex.model == "shogun-worker"
    assert codex.codex.sandbox == "workspace-write"
    assert codex.codex.config["model_provider"] == "vllm"
    assert codex.codex.args == ["--full-auto"]
    assert codex.env == {"OPENAI_API_KEY": "local-key"}
    assert codex.claude.permission_mode == "auto"

    claude = build_agent_config(
        OmegaConf.create(
            {
                "backend": "Claude",
                "claude": {
                    "model": "sonnet",
                    "allowed_tools": ["Read", "Bash"],
                    "max_turns": 5,
                },
            }
        )
    )
    assert claude.backend == "claude" and claude.claude.model == "sonnet"
    assert claude.claude.allowed_tools == ["Read", "Bash"]
    assert claude.claude.max_turns == 5


@pytest.mark.parametrize("backend", ["", "openai", "vibe"])
def test_build_agent_config_rejects_unsupported_backends(backend):
    with pytest.raises(ValueError, match="backend must be one of 'codex', 'claude'"):
        build_agent_config({"backend": backend})


def test_render_prompt_lists_files_and_leaves_the_schema_to_the_cli():
    """The backends enforce the schema natively, so the prompt only names files."""
    request = _request(
        output_schema={"type": "object"}, context_files={"program": "/s/program.md"}
    )
    prompt = render_prompt(request)
    assert prompt.startswith("Task: t\n\nFollow the requested output shape exactly.")
    assert "/s/program.md" in prompt
    assert '"type": "object"' not in prompt


def test_cli_agent_returns_the_schema_constrained_reply(tmp_path):
    agent = _claude_agent(tmp_path, _fake_claude(tmp_path, EARLY_STOP_REPLY))
    request = _request(output_schema=load_schema("early_stop"))

    response = agent.run(request, artifact_dir=tmp_path / "artifacts")

    assert response.status == "success"
    assert response.structured == EARLY_STOP_REPLY
    assert response.thread_id == "s1"
    assert (tmp_path / "artifacts" / "agent_schema.json").is_file()


def test_cli_agent_fails_a_reply_that_violates_the_schema(tmp_path):
    reply = {"should_stop": "maybe", "reason": "ok", "key_metrics": []}
    agent = _claude_agent(tmp_path, _fake_claude(tmp_path, reply))
    request = _request(output_schema=load_schema("early_stop"))

    response = agent.run(request, artifact_dir=tmp_path / "artifacts")

    assert response.status == "failure"
    assert "should_stop" in response.message
    assert "parse_error" in response.artifacts


def test_cli_agent_reports_a_missing_executable(tmp_path):
    agent = _claude_agent(tmp_path, "no-such-agent-cli")
    response = agent.run(_request(), artifact_dir=tmp_path / "artifacts")
    assert response.status == "failure"
    assert "no-such-agent-cli" in response.message


def test_relative_artifacts_and_failed_reply_are_archived(tmp_path, monkeypatch):
    """Use absolute paths for child processes and retain failed parsed output."""
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    script = _fake_claude(tmp_path, {"should_stop": False})
    script.write_text(script.read_text() + "sys.exit(1)\n")
    monkeypatch.chdir(tmp_path)
    agent = _claude_agent(recipe, script)
    request = _request(output_schema={"type": "object"})

    response = agent.run(request, artifact_dir="artifacts")

    assert response.status == "failure"
    assert '"should_stop"' in (tmp_path / "artifacts" / "agent_output.txt").read_text()
    archived = tmp_path / "artifacts" / "agent_calls"
    assert '"should_stop"' in next(archived.glob("*/agent_output.txt")).read_text()


# ------------------------------------------------------------------ study session


class RecordingDelegate:
    """Delegate that records requests and answers with a fixed thread id."""

    def __init__(self):
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append(request)
        return AgentResponse(
            status="success", content="{}", message="ok", thread_id="t1"
        )


def _session_client(tmp_path, delegate):
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    return StudySessionAgentClient(delegate, state, "s1", study_dir, tmp_path)


def test_study_session_replaces_the_objective_and_keeps_context_files(tmp_path):
    """The session points the agent at the study files; task files stay as given."""
    delegate = RecordingDelegate()
    client = _session_client(tmp_path, delegate)
    request = AgentRequest(
        task="implement_code",
        objective="obj",
        context_files={"note": "Edit src/model.py to add layer norm."},
    )

    assert client.run(request).status == "success"

    (seen,) = delegate.requests
    assert seen.context_files == {"note": "Edit src/model.py to add layer norm."}
    assert "program.md" in seen.objective and "obj" not in seen.objective


def test_stop_blocks_submissions_but_not_status_queries(tmp_path):
    """STOP is checked under the session lock without blocking job queries."""
    delegate = RecordingDelegate()
    client = _session_client(tmp_path, delegate)
    (tmp_path / "study" / "STOP").write_text("stop")
    with pytest.raises(SubmissionCancelledError):
        client.run(_request(task="job_submit"))
    assert client.run(_request(task="job_status")).status == "success"
    assert [request.task for request in delegate.requests] == ["job_status"]
