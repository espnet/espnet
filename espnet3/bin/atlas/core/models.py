"""Shared Atlas data models."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from omegaconf import DictConfig, OmegaConf

from espnet3.bin.atlas.core import AtlasError

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
    from espnet3.bin.atlas.core.state import StateStore


@dataclass
class Study:
    """One row of a study's persistent record, as read from/written to state."""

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
    """One row of a submitted job's persistent record (Slurm or local process)."""

    job_id: str
    study_id: str
    trial_id: str | None
    node_run_id: str | None
    backend: str
    external_id: str | None
    status: str
    command_json: str
    resources_json: str | None
    workdir: str | None
    stdout_path: str | None
    stderr_path: str | None
    job_type: str
    created_at: str
    updated_at: str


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
        """Build ``Resources`` from an OmegaConf node or mapping."""
        if config is None:
            return cls()
        if OmegaConf.is_config(config):
            values = OmegaConf.to_container(config, resolve=True)
        else:
            values = dict(config) if hasattr(config, "items") else vars(config)
        fields = ("gpus", "cpus", "nodes", "mem", "time")
        known = {key: values.get(key) for key in fields}
        extra = dict(values.get("extra", {}) or {})
        extra.update(
            {
                key: value
                for key, value in values.items()
                if key not in (*fields, "extra")
            }
        )
        return cls(
            gpus=int(known["gpus"] or 0),
            cpus=int(known["cpus"] or 1),
            nodes=int(known["nodes"] or 1),
            mem=known["mem"],
            time=known["time"],
            extra=extra,
        )

    def merge_with(self, override: "Resources | None") -> "Resources":
        """Layer a node-level resource override onto this (study-level) default."""
        if override is None:
            return Resources(
                self.gpus, self.cpus, self.nodes, self.mem, self.time, dict(self.extra)
            )
        return Resources(
            gpus=override.gpus or self.gpus,
            cpus=override.cpus if override.cpus != 1 else self.cpus,
            nodes=override.nodes if override.nodes != 1 else self.nodes,
            mem=override.mem or self.mem,
            time=override.time or self.time,
            extra={**self.extra, **override.extra},
        )


@dataclass
class NodeConfig:
    """One node of a loaded graph YAML, as parsed by ``load_graph``."""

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
    """A study's static stage graph, as loaded from ``graph.yaml``."""

    name: str
    version: int
    start: str
    nodes: dict[str, NodeConfig]

    def route(self, node_name: str, status: str) -> str | None:
        """Return the next node's name for a stage result, or ``None`` if terminal."""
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
    """One task sent to the configured coding agent (Codex or Claude Code)."""

    task: str
    objective: str
    knowledge: str
    repo_context: str
    trial_history_csv: str
    latest_metrics: dict[str, Any]
    context_files: dict[str, str]
    allowed_actions: list[str]
    output_schema: dict[str, Any]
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
    """One proposed/run hyperparameter or architecture experiment."""

    trial_id: str
    study_id: str
    status: TrialStatus
    config_patch: dict[str, Any]
    resolved_config_path: Path | None
    rationale: str
    expected_effect: str
    risk: str
    score: float | None
    score_name: str | None
    decision: str | None
    parent_trial_id: str | None
    attempt_count: int
    created_at: str
    updated_at: str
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
]


@dataclass
class StageResult:
    """The outcome of one ``BaseStage.run`` call, used to route the graph."""

    status: StageStatus
    message: str = ""
    next_node: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return this result as a plain dict with all five fields."""
        return {
            "status": self.status,
            "message": self.message,
            "next_node": self.next_node,
            "payload": self.payload,
            "artifacts": self.artifacts,
        }

    def to_json(self) -> str:
        r"""Serialize this result to JSON, for the stage marker file."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> "StageResult":
        """Reconstruct a result from the JSON written by :meth:`to_json`."""
        return cls(**json.loads(text))


@dataclass
class StageContext:
    """Everything one node run of ``BaseStage.run`` needs to do its work."""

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
        """Return this run's trial directory: ``study_dir/trials/<trial_id>``."""
        assert self.current_trial is not None
        return self.study_dir / "trials" / self.current_trial.trial_id

    def get_artifact_dir(self, *parts: str) -> Path:
        """Return this node run's artifact directory, optionally with subparts."""
        return self.study_dir / "node_runs" / self.run_id / Path(*parts)
