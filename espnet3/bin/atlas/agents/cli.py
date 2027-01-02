"""Claude Code and Codex command-line agent."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
import uuid
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from espnet3.bin.atlas.agents.backends import backend_classes, create_backend
from espnet3.bin.atlas.core.models import AgentRequest, AgentResponse
from espnet3.bin.atlas.resources import load_agent_defaults, load_prompt


def build_agent_config(config) -> DictConfig:
    """Merge ``atlas.agent`` settings over the packaged defaults and validate them."""
    merged = OmegaConf.merge(load_agent_defaults(), config or {})
    backend = str(merged.backend or "").lower()
    if backend not in backend_classes():
        names = ", ".join(repr(name) for name in backend_classes())
        raise ValueError(f"atlas.agent.backend must be one of {names}")
    merged.backend = backend
    return merged


def render_prompt(request: AgentRequest) -> str:
    """Render an ``AgentRequest`` into the plain-text prompt sent to the agent."""

    def dump(value) -> str:
        return json.dumps(value, ensure_ascii=False, indent=2)

    return load_prompt(
        "agent_request",
        task=request.task,
        objective=request.objective.strip(),
        latest_metrics=dump(request.latest_metrics),
        context_files=dump(request.context_files),
        inflight_patches=dump(request.inflight_patches),
        allowed_actions=", ".join(request.allowed_actions),
    )


class CliAgent:
    """Run a coding-agent CLI as a subprocess and read its reply."""

    def __init__(self, config, recipe_dir: Path, sleep=time.sleep) -> None:
        """Configure the agent CLI wrapper; ``sleep`` paces the retries."""
        self.config = build_agent_config(config)
        self.backend = create_backend(self.config)
        self.env = {str(key): str(value) for key, value in self.config.env.items()}
        self.recipe_dir = Path(recipe_dir).resolve()
        self.cwd = Path(self.config.cwd or self.recipe_dir).resolve()
        self.sleep = sleep

    def run(self, request: AgentRequest, artifact_dir=None) -> AgentResponse:
        """Invoke the CLI, retrying a failed call ``retries`` times with backoff.

        A reply that violates its schema is not retried: the agent answered, and
        the session client decides what to do with the invalid answer.
        """
        if artifact_dir is None:
            raise ValueError("artifact_dir is required for CliAgent")
        retries = int(self.config.retries)
        for attempt in range(retries + 1):
            response = self.invoke(request, artifact_dir)
            if response.status == "success" or "parse_error" in response.artifacts:
                return response
            if attempt == retries:
                return response
            self.sleep(2**attempt)
        return response

    def invoke(self, request: AgentRequest, artifact_dir) -> AgentResponse:
        """Execute one CLI invocation and validate its final structured response."""
        artifact_dir = Path(artifact_dir).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        invocation_dir = artifact_dir / "agent_calls" / f"call_{uuid.uuid4().hex}"
        invocation_dir.mkdir(parents=True)
        (artifact_dir / "agent_parse_error.json").unlink(missing_ok=True)

        def write(name: str, value: str) -> Path:
            """Keep both the latest artifact and an immutable per-invocation copy."""
            path = artifact_dir / name
            path.write_text(value, encoding="utf-8")
            (invocation_dir / name).write_text(value, encoding="utf-8")
            return path

        prompt = render_prompt(request)
        artifacts = {"invocation": str(invocation_dir)}
        for key, name, text in (
            ("prompt", "agent_prompt.txt", prompt),
            ("output", "agent_output.txt", ""),
            ("stdout", "agent_stdout.log", ""),
            ("stderr", "agent_stderr.log", ""),
            ("events", "agent_events.jsonl", ""),
        ):
            artifacts[key] = str(write(name, text))
        schema_path = artifact_dir / "agent_schema.json"
        if request.output_schema:
            write(schema_path.name, json.dumps(request.output_schema, indent=2))

        def fail(message: str, content: str = "", thread_id=None) -> AgentResponse:
            return AgentResponse(
                status="failure",
                message=message,
                content=content,
                thread_id=thread_id,
                artifacts=artifacts,
            )

        invocation = self.backend.build_command(
            request,
            prompt,
            cwd=self.cwd,
            output_path=Path(artifacts["output"]),
            schema_path=schema_path,
        )
        command = invocation.argv
        has_input = invocation.stdin is not None
        env = {**os.environ, **self.backend.build_env(self.recipe_dir), **self.env}
        # Run the CLI in its own session so a timeout kills the whole process
        # group rather than leaving tool processes writing to the trial workspace.
        use_process_group = hasattr(os, "killpg") and hasattr(os, "getpgid")
        try:
            popen = subprocess.Popen(
                command,
                stdin=subprocess.PIPE if has_input else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.cwd,
                env=env,
                start_new_session=use_process_group,
            )
        except FileNotFoundError:
            return fail(f"Agent executable was not found: {command[0]}")
        try:
            stdout, stderr = popen.communicate(
                input=invocation.stdin if has_input else None,
                timeout=self.config.timeout_sec,
            )
        except subprocess.TimeoutExpired:
            if use_process_group:
                try:
                    os.killpg(os.getpgid(popen.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                popen.kill()
            try:
                stdout, stderr = popen.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
            write("agent_stdout.log", stdout or "")
            write("agent_stderr.log", stderr or "")
            write("agent_events.jsonl", stdout or "")
            return fail(f"Agent CLI timed out after {self.config.timeout_sec} seconds.")
        write("agent_stdout.log", stdout)
        write("agent_stderr.log", stderr)
        write("agent_events.jsonl", stdout)
        self.backend.record_usage(artifact_dir, request, command, stdout)
        parsed = self.backend.parse(stdout, Path(artifacts["output"]))
        content, thread_id = parsed.content, parsed.thread_id
        write("agent_output.txt", content)
        if popen.returncode != 0:
            return fail(
                f"Agent CLI failed with exit code {popen.returncode}: "
                f"{' '.join(shlex.quote(part) for part in command)}",
                stderr.strip() or stdout.strip(),
                thread_id,
            )
        if parsed.error:
            return fail(parsed.error, content, thread_id)
        structured = {}
        if request.output_schema:
            try:
                structured = json.loads(content)
                if not isinstance(structured, dict):
                    raise ValueError(f"expected a JSON object, got {content[:80]!r}")
                self._validate_output(structured, request.output_schema)
            except ValueError as exc:
                error = json.dumps({"task": request.task, "error": str(exc)}, indent=2)
                artifacts["parse_error"] = str(write("agent_parse_error.json", error))
                return fail(
                    f"Invalid structured agent output: {exc}", content, thread_id
                )
        return AgentResponse(
            status="success",
            message="Agent CLI completed.",
            content=content,
            structured=structured,
            thread_id=thread_id,
            artifacts=artifacts,
        )

    @staticmethod
    def _validate_output(value: dict, schema: dict) -> None:
        """Raise ``ValueError`` when ``value`` does not satisfy the JSON Schema."""
        if not schema:
            return
        from jsonschema import Draft202012Validator

        def error_location(error) -> list:
            return list(error.path)

        errors = sorted(
            Draft202012Validator(schema).iter_errors(value), key=error_location
        )
        if errors:
            error = errors[0]
            where = ".".join(str(part) for part in error.path) or "root"
            raise ValueError(f"{where}: {error.message}")
