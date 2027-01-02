"""Tests for the packaged Atlas prompt templates and reply schemas."""

from __future__ import annotations

import json
import re
from importlib import resources

import pytest

from espnet3.bin.atlas.resources import load_prompt, load_schema

_PROMPTS = resources.files("espnet3.bin.atlas").joinpath("resources", "prompts")


def _schema_names() -> list[str]:
    """Names of the packaged reply schemas (``_definitions`` only holds ``$defs``)."""
    schemas = resources.files("espnet3.bin.atlas").joinpath("resources", "schemas")
    return [
        path.name[:-5]
        for path in schemas.iterdir()
        if path.name.endswith(".json") and not path.name.startswith("_")
    ]


def test_load_prompt_substitutes_every_placeholder_without_rescanning_values():
    text = load_prompt("job_operate", instructions="bad ${thing} {x}")

    assert text.endswith("bad ${thing} {x}")
    assert not text.endswith("\n")


def test_load_prompt_rejects_missing_values():
    with pytest.raises(KeyError):
        load_prompt("job_operate")


def test_every_template_is_loadable_with_exactly_its_placeholders():
    for path in _PROMPTS.iterdir():
        if not path.name.endswith(".md"):
            continue
        names = set(re.findall(r"\$\{(\w+)\}", path.read_text(encoding="utf-8")))
        text = load_prompt(path.name[:-3], **{name: f"<{name}>" for name in names})
        assert "${" not in text, path.name


def test_missing_schema_raises():
    with pytest.raises(FileNotFoundError):
        load_schema("does_not_exist")


def test_every_packaged_schema_is_a_valid_json_schema():
    from jsonschema import Draft202012Validator

    names = _schema_names()
    assert {"job_submit", "job_status", "early_stop"} <= set(names)
    for name in names:
        Draft202012Validator.check_schema(load_schema(name))


def test_load_schema_inlines_the_shared_definitions():
    """``$ref`` entries are replaced before a schema reaches a CLI or validator."""
    schema = load_schema("debug")
    patches = schema["properties"]["config_patches"]["properties"]
    for role in ("training", "inference"):
        item = patches[role]["items"]
        assert item["properties"]["key"] == {"type": "string"}
        assert item["required"] == ["key", "value"]
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema


def test_every_packaged_schema_is_strict():
    """Constrained decoding needs closed objects with every property required."""

    def check(node, where):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False, where
                assert set(node["required"]) == set(node["properties"]), where
            for key, value in node.items():
                check(value, f"{where}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                check(value, f"{where}[{index}]")

    for name in _schema_names():
        check(load_schema(name), name)
