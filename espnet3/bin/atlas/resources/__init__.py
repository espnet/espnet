"""Prompt templates, JSON schemas and defaults shipped with Atlas, and their loaders."""

from __future__ import annotations

import json
from importlib.resources import files
from string import Template
from typing import Any

from omegaconf import DictConfig, OmegaConf

_ROOT = files(__package__)


def load_prompt(name: str, **values: Any) -> str:
    """Render the prompt template ``resources/prompts/<name>.md``."""
    text = _ROOT.joinpath("prompts", f"{name}.md").read_text(encoding="utf-8")
    return Template(text.removesuffix("\n")).substitute(
        {key: str(value) for key, value in values.items()}
    )


def load_schema(name: str) -> dict[str, Any]:
    """Read the JSON file ``resources/schemas/<name>.json``."""
    text = _ROOT.joinpath("schemas", f"{name}.json").read_text(encoding="utf-8")
    return json.loads(text)


def load_atlas_defaults() -> DictConfig:
    """Read ``resources/atlas_defaults.yaml``, the defaults of a study config."""
    text = _ROOT.joinpath("atlas_defaults.yaml").read_text(encoding="utf-8")
    return OmegaConf.create(text)


def load_agent_defaults() -> DictConfig:
    """Read ``resources/agent_defaults.yaml``, the defaults of ``atlas.agent``."""
    text = _ROOT.joinpath("agent_defaults.yaml").read_text(encoding="utf-8")
    return OmegaConf.create(text)
