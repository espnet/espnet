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


def _read_schema_file(name: str) -> dict[str, Any]:
    """Read ``resources/schemas/<name>.json`` as written."""
    text = _ROOT.joinpath("schemas", f"{name}.json").read_text(encoding="utf-8")
    return json.loads(text)


def _definition(reference: str, local_definitions: dict[str, Any]) -> Any:
    """Return the ``$defs`` entry named by ``[<file>.json]#/$defs/<name>``."""
    file_name, _, pointer = reference.partition("#")
    if not pointer.startswith("/$defs/"):
        raise ValueError(f"Unsupported schema reference: {reference!r}")
    definitions = local_definitions
    if file_name:
        definitions = _read_schema_file(file_name.removesuffix(".json"))["$defs"]
    return definitions[pointer.removeprefix("/$defs/")]


def _inline_references(node: Any, local_definitions: dict[str, Any]) -> Any:
    """Replace every ``$ref`` by its definition and drop ``$defs`` blocks."""
    if isinstance(node, dict):
        if "$ref" in node:
            definition = _definition(node["$ref"], local_definitions)
            return _inline_references(definition, local_definitions)
        return {
            key: _inline_references(value, local_definitions)
            for key, value in node.items()
            if key != "$defs"
        }
    if isinstance(node, list):
        return [_inline_references(item, local_definitions) for item in node]
    return node


def load_schema(name: str) -> dict[str, Any]:
    """Read ``resources/schemas/<name>.json`` with its ``$ref`` entries inlined."""
    schema = _read_schema_file(name)
    return _inline_references(schema, schema.get("$defs", {}))


def load_atlas_defaults() -> DictConfig:
    """Read ``resources/atlas_defaults.yaml``, the defaults of a study config."""
    text = _ROOT.joinpath("atlas_defaults.yaml").read_text(encoding="utf-8")
    return OmegaConf.create(text)


def load_agent_defaults() -> DictConfig:
    """Read ``resources/agent_defaults.yaml``, the defaults of ``atlas.agent``."""
    text = _ROOT.joinpath("agent_defaults.yaml").read_text(encoding="utf-8")
    return OmegaConf.create(text)
