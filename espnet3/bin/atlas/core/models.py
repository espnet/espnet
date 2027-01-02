"""Shared Atlas data models."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from omegaconf import DictConfig, OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.utils import get_utc_now

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
    from espnet3.bin.atlas.core.state import StateStore


@dataclass
class Study:
    """One row of a study's persistent record."""

    study_id: str
    study_dir: str
    status: str
    created_at: str
    updated_at: str
    current_best_trial_id: str | None = None
    agent_session_id: str | None = None
    is_agent_context_initialized: bool = False


@dataclass
class JobRecord:
    """One row of a submitted job's persistent record."""

    job_id: str
    study_id: str
    status: str
    command_json: str
    job_type: str
    backend: str = "pending"
    trial_id: str | None = None
    node_run_id: str | None = None
    external_id: str | None = None
    resources_json: str | None = None
    workdir: str | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    created_at: str = field(default_factory=get_utc_now)
    updated_at: str = field(default_factory=get_utc_now)


@dataclass
class Resources:
    """Compute resource limits requested for a submitted job."""

    gpus: int = 0
    cpus: int = 1
    nodes: int = 1
    mem: str | None = None
    time: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config) -> "Resources":
        """Build ``Resources`` from an OmegaConf node or mapping.

        Keys other than the resource fields are kept under ``extra``.
        """
        if config is None:
            return cls()
        if OmegaConf.is_config(config):
            values = OmegaConf.to_container(config, resolve=True)
        else:
            values = dict(config) if hasattr(config, "items") else vars(config)
        known = {"gpus", "cpus", "nodes", "mem", "time", "extra"}
        extra = dict(values.get("extra") or {})
        for key, value in values.items():
            if key not in known:
                extra[key] = value
        return cls(
            gpus=int(values.get("gpus") or 0),
            cpus=int(values.get("cpus") or 1),
            nodes=int(values.get("nodes") or 1),
            mem=values.get("mem"),
            time=values.get("time"),
            extra=extra,
        )

    def merge_with(self, override: "Resources | None") -> "Resources":
        """Layer a node-level override onto this study-level default.

        An override field still at its default value keeps the study value.
        """
        merged = Resources(
            self.gpus, self.cpus, self.nodes, self.mem, self.time, dict(self.extra)
        )
        if override is None:
            return merged
        for resource_field in fields(Resources):
            if resource_field.name == "extra":
                continue
            value = getattr(override, resource_field.name)
            if value not in (resource_field.default, None, ""):
                setattr(merged, resource_field.name, value)
        merged.extra.update(override.extra)
        return merged


@dataclass
class NodeConfig:
    """One node of a loaded graph YAML."""

    name: str
    target: str
    execution: str
    resources: Resources | None
    skill: str | None = None
    skill_context: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    allowed_actions: list[str] = field(default_factory=list)
    trial_update_keys: list[str] = field(default_factory=list)
    output_file: str | None = None
    output_key: str | None = None
    output_append: bool = False
    fallback_output: str | None = None
    on: dict[str, str] = field(default_factory=dict)
    terminal: bool = False


@dataclass
class ResearchGraph:
    """A study's static stage graph."""

    name: str
    version: int
    start: str
    nodes: dict[str, NodeConfig]

    def route(self, node_name: str, status: str) -> str | None:
        """Return the next node for a stage result, or ``None`` if terminal."""
        node = self.nodes[node_name]
        if node.terminal:
            return None
        next_node = node.on.get(status)
        if next_node is None:
            raise AtlasError(
                f"Node '{node_name}' has no routing for status '{status}'. "
                f"Defined: {sorted(node.on.keys())}"
            )
        return next_node


@dataclass
class AgentRequest:
    """One task sent to the configured coding agent."""

    task: str
    objective: str = ""
    latest_metrics: dict[str, Any] = field(default_factory=dict)
    context_files: dict[str, str] = field(default_factory=dict)
    allowed_actions: list[str] = field(default_factory=list)
    output_schema: dict[str, Any] = field(default_factory=dict)
    inflight_patches: list[dict] = field(default_factory=list)
    resume_thread_id: str | None = None


@dataclass
class AgentResponse:
    """A coding agent's parsed response to one ``AgentRequest``."""

    status: Literal["success", "failure"]
    message: str
    content: str
    structured: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    thread_id: str | None = None


TrialStatus = Literal[
    "proposing",
    "proposed",
    "running",
    "completed",
    "failed",
    "timeout",
    "needs_resume",
    "accepted",
    "rejected",
    "cancelled",
    "early_stopped",
]


@dataclass
class Trial:
    """One proposed/run hyperparameter experiment."""

    trial_id: str
    study_id: str
    status: TrialStatus = "proposing"
    config_patch: dict[str, Any] = field(default_factory=dict)
    resolved_config_path: Path | None = None
    rationale: str = ""
    expected_effect: str = ""
    risk: str = ""
    score: float | None = None
    score_name: str | None = None
    decision: str | None = None
    parent_trial_id: str | None = None
    attempt_count: int = 0
    created_at: str = field(default_factory=get_utc_now)
    updated_at: str = field(default_factory=get_utc_now)
    recovery_active: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    reflection: str = ""
    next_suggestion: str = ""
    codex_thread_id: str | None = None
    extra_stages: list[str] = field(default_factory=list)


StageStatus = Literal[
    "success",
    "failure",
    "timeout",
    "retry",
    "duplicate",
    "skip",
    "accepted",
    "rejected",
    "continue",
    "done",
    "no_budget",
    "waiting_agent",
    "waiting_job",
    "terminal",
    "early_stopped",
]


@dataclass
class StageResult:
    """The outcome of one ``BaseStage.run`` call, used to route the graph."""

    status: StageStatus
    message: str = ""
    next_node: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize this result to JSON for the stage marker file."""
        return json.dumps(self.__dict__, ensure_ascii=False, indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> "StageResult":
        """Reconstruct a result from :meth:`to_json` output."""
        return cls(**json.loads(text))


@dataclass
class StageContext:
    """Everything one node run of ``BaseStage.run`` needs."""

    study_dir: Path
    recipe_dir: Path
    node_name: str
    run_id: str
    attempt_id: str
    graph: "ResearchGraph"
    config: DictConfig
    state: "StateStore"
    agent: Any
    logger: logging.Logger
    scheduler: "AtlasGraphRuntime"
    current_trial: Trial | None = None
    gpu_self_controller: bool = False

    def get_trial_dir(self) -> Path:
        """Return ``study_dir/trials/<trial_id>`` of the current trial."""
        assert self.current_trial is not None
        return self.study_dir / "trials" / self.current_trial.trial_id

    def get_artifact_dir(self, *parts: str) -> Path:
        """Return this node run's artifact directory."""
        return self.study_dir / "node_runs" / self.run_id / Path(*parts)

    @property
    def metric_name(self) -> str:
        """Return ``atlas.metric.name``."""
        return str(self.config.atlas.metric.name)

    @property
    def metric_mode(self) -> str:
        """Return ``atlas.metric.mode`` (``min`` or ``max``)."""
        return str(self.config.atlas.metric.mode)

    def best_trial(self, exclude: str | None = None) -> Trial | None:
        """Return the study's best scored trial, optionally excluding one."""
        return self.state.get_best_trial(
            self.scheduler.study_id, self.metric_name, self.metric_mode, exclude
        )

    def study_files(self) -> dict[str, str]:
        """Return the study files an agent reads on demand, by name."""
        return {
            "study_dir": str(self.study_dir),
            "recipe_dir": str(self.recipe_dir),
            "program": str(self.study_dir / "program.md"),
            "knowledge_pack": str(self.study_dir / "knowledge" / "knowledge_pack.md"),
            "trial_history": str(self.study_dir / "trials.csv"),
            "atlas_config": str(self.study_dir / "atlas.yaml"),
        }

    def request(self, task: str, **overrides) -> AgentRequest:
        """Build an ``AgentRequest`` that points the agent at the study's files."""
        values = {
            "latest_metrics": self.current_trial.metrics if self.current_trial else {},
            "context_files": {
                **self.study_files(),
                **overrides.pop("context_files", {}),
            },
        }
        values.update(overrides)
        return AgentRequest(task=task, **values)
