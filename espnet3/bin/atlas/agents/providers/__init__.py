"""Coding-agent CLI providers: how to call one CLI and how to read its reply."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from espnet3.bin.atlas.core.models import AgentRequest

PROVIDERS = ("codex", "claude")


@dataclass
class Invocation:
    """One subprocess call: its argument list and what to write to its stdin."""

    argv: list[str]
    stdin: str | None = None


@dataclass
class ParsedOutput:
    """What a provider read from a finished call's standard output."""

    content: str
    thread_id: str | None = None
    error: str | None = None


def parse_json_events(stdout: str) -> list[dict[str, Any]]:
    r"""Parse JSON-lines standard output into event dicts, skipping other lines."""
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def find_thread_id(events: list[dict[str, Any]]) -> str | None:
    """Return the first ``thread_id`` or ``session_id`` found in ``events``."""
    return next(
        (
            str(event[key])
            for event in events
            for key in ("thread_id", "session_id")
            if event.get(key)
        ),
        None,
    )


class Provider:
    """Interface of one coding-agent CLI."""

    def __init__(self, config: DictConfig) -> None:
        """Store the merged agent configuration."""
        self.config = config

    def build_command(
        self,
        request: AgentRequest,
        prompt: str,
        *,
        cwd: Path,
        output_path: Path,
        schema_path: Path,
    ) -> Invocation:
        """Build the subprocess call for one request."""
        raise NotImplementedError

    def build_env(self, recipe_dir: Path) -> dict[str, str]:
        """Return extra environment variables for the process."""
        return {}

    def parse(self, stdout: str, output_path: Path) -> ParsedOutput:
        """Read the final reply from a finished call."""
        raise NotImplementedError

    def record_usage(
        self,
        artifact_dir: Path,
        request: AgentRequest,
        argv: list[str],
        stdout: str,
    ) -> None:
        """Write token-usage records for a finished call, if the CLI reports any."""


def create_provider(config: DictConfig) -> Provider:
    """Create the provider named by ``config.provider``."""
    from espnet3.bin.atlas.agents.providers.claude import ClaudeProvider
    from espnet3.bin.atlas.agents.providers.codex import CodexProvider

    classes = {"codex": CodexProvider, "claude": ClaudeProvider}
    if config.provider not in classes:
        raise ValueError(f"Unknown agent provider: {config.provider!r}")
    return classes[config.provider](config)
