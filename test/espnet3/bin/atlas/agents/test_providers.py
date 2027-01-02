"""Tests for the Codex and Claude CLI providers."""

from __future__ import annotations

import json
import stat
import tomllib
from pathlib import Path

import pytest

from espnet3.bin.atlas.agents.cli import build_agent_config
from espnet3.bin.atlas.agents.providers import create_provider
from espnet3.bin.atlas.agents.providers.claude import _extract_content
from espnet3.bin.atlas.agents.providers.codex import (
    _collect_usage_objects,
    _copy_private_file,
    _format_toml_value,
)
from espnet3.bin.atlas.core.models import AgentRequest
from espnet3.bin.atlas.resources import load_schema


def _provider(name, **options):
    return create_provider(build_agent_config({"provider": name, name: options}))


def _build(provider, request):
    """Build the provider's command with fixed paths."""
    return provider.build_command(
        request,
        "prompt",
        cwd=Path("/work"),
        output_path=Path("/out.txt"),
        schema_path=Path("/schema.json"),
    )


def _lines(*events):
    return "\n".join(json.dumps(event) for event in events)


def _after(argv, option):
    """Return the argument following ``option`` in ``argv``."""
    return argv[argv.index(option) + 1]


# ------------------------------------------------------------------------ codex


def test_codex_build_command_fresh_run_with_all_options():
    """Pass sandbox, model, overrides, extra args and schema to codex exec."""
    provider = _provider(
        "codex",
        model="gpt-x",
        config={"model_reasoning_effort": "high", "flag": True, "retries": [1, 2]},
        args=["--extra"],
    )
    request = AgentRequest(task="t", output_schema=load_schema("early_stop"))

    invocation = _build(provider, request)

    argv = invocation.argv
    assert invocation.stdin == "prompt"
    assert argv[:5] == ["codex", "exec", "-C", "/work", "--json"]
    assert "--skip-git-repo-check" in argv
    assert _after(argv, "--sandbox") == "workspace-write"
    assert _after(argv, "--model") == "gpt-x"
    assert 'model_reasoning_effort="high"' in argv and "flag=true" in argv
    assert "retries=[1, 2]" in argv and "--extra" in argv
    assert _after(argv, "--output-schema") == "/schema.json"
    assert argv[-3:] == ["--output-last-message", "/out.txt", "-"]
    assert "--output-schema" not in _build(provider, AgentRequest(task="t")).argv


@pytest.mark.parametrize(
    "sandbox, expected, absent",
    [
        ("workspace-write", 'sandbox_mode="workspace-write"', "--sandbox"),
        ("danger-full-access", "--dangerously-bypass-approvals-and-sandbox", "-C"),
        (None, None, "--sandbox"),
    ],
)
def test_codex_build_command_sandbox_variants(sandbox, expected, absent):
    """Resume passes the sandbox as an override or bypass flag; unset omits it."""
    resume = (
        AgentRequest(task="t", resume_thread_id="th1")
        if sandbox
        else AgentRequest(task="t")
    )
    argv = _build(_provider("codex", sandbox=sandbox), resume).argv
    if sandbox:
        assert argv[:4] == ["codex", "exec", "resume", "th1"]
        assert expected in argv
    assert absent not in argv


@pytest.mark.parametrize(
    "value, text",
    [
        (True, "true"),
        (False, "false"),
        (3, "3"),
        (1.5, "1.5"),
        ('a"b', '"a\\"b"'),
        ([1, "x"], '[1, "x"]'),
        ({"k": [True]}, '{"k" = [true]}'),
    ],
)
def test_format_toml_value_serializes_supported_types(value, text):
    assert _format_toml_value(value) == text


@pytest.mark.parametrize("value, error", [(None, ValueError), (object(), TypeError)])
def test_format_toml_value_rejects_unsupported_values(value, error):
    with pytest.raises(error):
        _format_toml_value(value)


def test_toml_override_preserves_literal_nested_keys():
    """Dotted and spaced keys remain literal TOML keys."""
    value = {"a.b": {"x y": True}}
    assert tomllib.loads("value = " + _format_toml_value(value))["value"] == value


def test_collect_usage_objects_finds_nested_usage_and_token_fields():
    event = {
        "a": [{"usage": {"input_tokens": 1}}],
        "b": {"output_tokens": 2, "total_tokens": "x", "other": 1},
    }
    found = _collect_usage_objects(event)
    assert {"input_tokens": 1} in found and {"output_tokens": 2} in found
    assert _collect_usage_objects("scalar") == []


def test_build_env_creates_private_cache_home_and_copies_credentials(
    tmp_path, monkeypatch
):
    """Copy auth files once into a 0700 user-cache CODEX_HOME with 0600 mode."""
    user_home = tmp_path / "user"
    user_home.mkdir()
    (user_home / "auth.json").write_text("secret")
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("CODEX_HOME", str(user_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    recipe = tmp_path / "recipe"
    recipe.mkdir()

    env = _provider("codex").build_env(recipe)

    codex_home = Path(env["CODEX_HOME"])
    assert codex_home.is_relative_to(cache_home / "espnet-atlas" / "codex")
    assert not (recipe / ".codex").exists()
    assert stat.S_IMODE(codex_home.stat().st_mode) == 0o700
    auth_file = codex_home / "auth.json"
    assert auth_file.read_text() == "secret"
    assert stat.S_IMODE(auth_file.stat().st_mode) == 0o600
    (user_home / "auth.json").write_text("new")
    _provider("codex").build_env(recipe)
    assert auth_file.read_text() == "secret"


def test_private_copy_failed_source_leaves_no_destination(tmp_path):
    destination = tmp_path / "auth.json"
    with pytest.raises(FileNotFoundError):
        _copy_private_file(tmp_path / "missing", destination)
    assert not destination.exists() and list(tmp_path.iterdir()) == []


def test_codex_parse_prefers_the_message_file_then_the_last_agent_message(tmp_path):
    provider = _provider("codex")
    output = tmp_path / "out.txt"
    assert provider.parse("not json\n", output) == provider.parse("", output)
    assert (
        provider.parse("", output).content,
        provider.parse("", output).thread_id,
    ) == (
        "",
        None,
    )
    stdout = _lines(
        {"type": "thread.started", "thread_id": "th1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": " hi "}},
    )
    parsed = provider.parse(stdout, output)
    assert (parsed.content, parsed.thread_id) == ("hi", "th1")
    output.write_text("from file\n")
    assert provider.parse(stdout, output).content == "from file"


def test_codex_record_usage_appends_history_with_or_without_usage(tmp_path):
    provider = _provider("codex")
    request = AgentRequest(task="t")

    provider.record_usage(tmp_path, request, ["codex"], "")
    summary = json.loads((tmp_path / "agent_usage.json").read_text())
    assert summary["last_usage"] == {} and summary["event_count"] == 0

    events = _lines({"type": "turn.completed", "usage": {"input_tokens": 3}})
    provider.record_usage(tmp_path, request, ["codex", "exec"], events)
    summary = json.loads((tmp_path / "agent_usage.json").read_text())
    assert summary["last_usage"] == {"input_tokens": 3}
    history = (tmp_path / "agent_usage_history.jsonl").read_text().splitlines()
    assert len(history) == 2


# ----------------------------------------------------------------------- claude


def test_claude_build_command_defaults():
    invocation = _build(_provider("claude"), AgentRequest(task="t"))
    assert invocation.stdin == "prompt"
    assert invocation.argv == [
        "claude",
        "--print",
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        "auto",
    ]


def test_claude_build_command_with_all_options():
    """Add model, effort, turns, tool lists, args, schema and resume."""
    provider = _provider(
        "claude",
        model="m",
        effort="high",
        max_turns=5,
        allowed_tools=["Read", "Grep"],
        disallowed_tools=["Bash"],
        args=["--x"],
    )
    schema = load_schema("early_stop")
    request = AgentRequest(task="t", output_schema=schema, resume_thread_id="sess")

    argv = _build(provider, request).argv

    assert _after(argv, "--model") == "m" and _after(argv, "--effort") == "high"
    assert _after(argv, "--max-turns") == "5"
    allowed = argv.index("--allowedTools")
    assert argv[allowed + 1 : allowed + 3] == ["Read", "Grep"]
    assert _after(argv, "--disallowedTools") == "Bash"
    assert "--x" in argv
    assert json.loads(_after(argv, "--json-schema")) == schema
    assert _after(argv, "--resume") == "sess"
    assert "--tools" not in argv
    assert "--json-schema" not in _build(provider, AgentRequest(task="t")).argv


def test_claude_build_command_respond_only_disables_tools_and_mcp():
    request = AgentRequest(task="t", allowed_actions=["respond_only"])
    argv = _build(_provider("claude"), request).argv
    assert _after(argv, "--tools") == ""
    assert "--strict-mcp-config" in argv
    assert _after(argv, "--mcp-config") == '{"mcpServers":{}}'


def test_extract_content_serializes_structured_output_and_falls_back():
    assert _extract_content([{"type": "result", "structured_output": [1]}]) == "[1]"
    assert _extract_content([{"type": "result", "result": " hi "}]) == "hi"
    assistant = [
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "tool_use"},
                    {"type": "text", "text": "b"},
                ]
            },
        },
        {"type": "user"},
    ]
    assert _extract_content(assistant) == "a\nb"
    assert _extract_content([]) == ""


def test_claude_parse_reads_the_result_event_session_and_native_output(tmp_path):
    provider = _provider("claude")
    parsed = provider.parse(
        _lines(
            {"type": "system", "session_id": "s1"},
            {"type": "result", "is_error": False, "result": '{"a": 1}'},
        ),
        tmp_path / "out.txt",
    )
    assert (parsed.content, parsed.thread_id, parsed.error) == ('{"a": 1}', "s1", None)
    native = provider.parse(
        _lines({"type": "result", "structured_output": {"x": 1}, "result": "prose"}),
        tmp_path / "out.txt",
    )
    assert json.loads(native.content) == {"x": 1}


@pytest.mark.parametrize(
    "events, message",
    [
        ([], "no final result event"),
        (
            [{"type": "result", "is_error": True, "subtype": "error_max_turns"}],
            "max_turns",
        ),
    ],
)
def test_claude_parse_reports_a_failed_stream(tmp_path, events, message):
    parsed = _provider("claude").parse(_lines(*events), tmp_path / "o")
    assert message in parsed.error
