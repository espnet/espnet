"""Graph loading and routing."""

from __future__ import annotations

import importlib
import sys
import typing
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.models import NodeConfig, NodeRole, ResearchGraph
from espnet3.bin.atlas.resources import load_schema


def load_stage_class(target: str, recipe_dir: Path | None = None) -> type:
    """Import a stage class from its dotted path."""
    if recipe_dir is not None and str(recipe_dir.resolve()) not in sys.path:
        sys.path.insert(0, str(recipe_dir.resolve()))
    module_path, class_name = target.rsplit(".", 1)
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        hint = ""
        if recipe_dir is not None:
            module_file = recipe_dir / f"{module_path.replace('.', '/')}.py"
            hint = (
                f"\nIf this is recipe-local, verify recipe_dir='{recipe_dir}' and "
                f"module file '{module_file}'."
            )
        raise AtlasError(
            f"Cannot import module '{module_path}' for stage target '{target}'."
            f"{hint}\nOriginal error: {exc}"
        ) from exc
    if not hasattr(module, class_name):
        raise AtlasError(f"Module '{module_path}' has no class '{class_name}'.")
    return getattr(module, class_name)


def _load_node(name: str, node_config, recipe_dir) -> NodeConfig:
    """Validate one node mapping of a graph YAML and build its ``NodeConfig``."""
    if not isinstance(node_config, dict):
        raise AtlasError(f"Node '{name}' must be a mapping.")
    target = str(node_config.get("target") or "")
    if not target:
        raise AtlasError(f"Node '{name}' needs a `target` stage class.")
    load_stage_class(target, recipe_dir=recipe_dir)
    execution = str(node_config.get("execution", "local"))
    if execution not in {"local", "submission"}:
        raise AtlasError(
            f"Node '{name}' execution must be 'local' or 'submission', "
            f"got {execution!r}."
        )
    on = node_config.get("on", {})
    if not isinstance(on, dict):
        raise AtlasError(f"Node '{name}' routing must be a mapping.")
    output_schema = dict(node_config.get("output_schema", {}) or {})
    if node_config.get("schema"):  # a packaged reply schema the node's fields extend
        packaged = load_schema(str(node_config["schema"]))
        output_schema = {**packaged["properties"], **output_schema}
    for field_name, field_schema in output_schema.items():
        if not isinstance(field_schema, dict) or "type" not in field_schema:
            raise AtlasError(
                f"Node '{name}' output_schema.{field_name} must be a JSON Schema "
                "with a `type`, e.g. {type: string, description: ...}."
            )
    update_keys = node_config.get("trial_update_keys") or []
    for key in (node_config.get("output_key"), *update_keys):
        if key and key not in output_schema:
            raise AtlasError(
                f"Node '{name}' uses '{key}' but does not declare it in output_schema."
            )
    if "status" in output_schema or "message" in output_schema:
        raise AtlasError(
            f"Node '{name}' output_schema must not declare status or message; "
            "they are added for every skill node."
        )

    def optional_text(key):
        return str(node_config[key]) if node_config.get(key) else None

    role = optional_text("role")
    if role is not None and role not in typing.get_args(NodeRole):
        raise AtlasError(
            f"Node '{name}' role must be one of {typing.get_args(NodeRole)}, "
            f"got {role!r}."
        )
    if node_config.get("reuse_output") and not node_config.get("output_file"):
        raise AtlasError(f"Node '{name}' reuse_output needs an output_file.")

    if "resources" in node_config:
        raise AtlasError(
            f"Node '{name}' declares resources; job resources come only from "
            "atlas.submission.resources in the study config."
        )
    return NodeConfig(
        name=name,
        target=target,
        execution=execution,
        skill=optional_text("skill"),
        skill_context=dict(node_config.get("skill_context", {}) or {}),
        output_schema=output_schema,
        allowed_actions=[
            str(action) for action in node_config.get("allowed_actions") or []
        ],
        trial_update_keys=[str(key) for key in update_keys],
        output_file=optional_text("output_file"),
        output_key=optional_text("output_key"),
        output_append=bool(node_config.get("output_append", False)),
        fallback_output=optional_text("fallback_output"),
        on=on,
        terminal=bool(node_config.get("terminal", False)),
        role=role,
        reuse_output=bool(node_config.get("reuse_output", False)),
    )


def load_graph(path: Path, recipe_dir: Path | None = None) -> ResearchGraph:
    """Load and validate a graph YAML, including its stage imports."""
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict):
        raise AtlasError(f"Graph YAML must be a mapping: {path}")
    nodes_raw = raw.get("nodes")
    if not isinstance(nodes_raw, dict) or not nodes_raw:
        raise AtlasError("Graph must define non-empty `nodes` mapping.")
    nodes = {}
    for name, node_config in nodes_raw.items():
        nodes[name] = _load_node(name, node_config, recipe_dir)
    for name, node in nodes.items():
        for status, destination in node.on.items():
            if not isinstance(destination, str) or destination not in nodes:
                raise AtlasError(
                    f"Node '{name}' route '{status}' references "
                    f"undefined node {destination!r}."
                )
    for role in typing.get_args(NodeRole):
        holders = [name for name, node in nodes.items() if node.role == role]
        if len(holders) > 1:
            raise AtlasError(
                f"Only one node may have role '{role}', got {', '.join(holders)}."
            )
    start = raw.get("start")
    if start not in nodes:
        raise AtlasError(f"Graph start node '{start}' is not defined.")
    return ResearchGraph(
        name=str(raw.get("name", path.stem)),
        version=int(raw.get("version", 1)),
        start=start,
        nodes=nodes,
    )
