"""Builders and doubles shared by the Atlas tests."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import (
    AgentResponse,
    JobRecord,
    NodeConfig,
    ResearchGraph,
    Resources,
    StageContext,
    Trial,
)
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import get_utc_now

STUDY = "study"
NOW = "2020-01-01T00:00:00+00:00"

TRAINING_YAML = """\
optimizer:
  lr: 0.01
  eps: 1.0e-8
tokenizer:
  vocab_size: 100
model:
  vocab_size: ${tokenizer.vocab_size}
dataset:
  preprocessor:
    speed: 1
trainer:
  max_epochs: 2
  logger:
    name: base
exp_dir: base_exp
"""
INFERENCE_YAML = "inference_dir: base_inf\nbeam: 4\nexp_dir: x\n"
METRICS_YAML = "metric: wer\ninference_dir: base_inf\n"


def load_yaml(path):
    """Load a YAML file as plain containers."""
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def _trial(trial_id="trial_000001", score=None, score_name="wer", **kwargs):
    """Build a minimal trial; any field can be overridden."""
    fields = dict(
        trial_id=trial_id,
        study_id=STUDY,
        status="proposed",
        config_patch={},
        resolved_config_path=None,
        rationale="",
        expected_effect="",
        risk="",
        score=score,
        score_name=score_name,
        decision=None,
        parent_trial_id=None,
        attempt_count=0,
        created_at=get_utc_now(),
        updated_at=get_utc_now(),
    )
    fields.update(kwargs)
    return Trial(**fields)


def _job(job_id="job_1", status="running", job_type="trial", **kwargs):
    """Build a minimal job record; any field can be overridden."""
    fields = dict(
        job_id=job_id,
        study_id=STUDY,
        trial_id=None,
        node_run_id=None,
        backend="local",
        external_id=f"ext_{job_id}",
        status=status,
        command_json="{}",
        resources_json=None,
        workdir=None,
        stdout_path=None,
        stderr_path=None,
        job_type=job_type,
        created_at=NOW,
        updated_at=NOW,
    )
    fields.update(kwargs)
    return JobRecord(**fields)


def _node(name, execution="local", target=None, **kwargs):
    """Build a graph node config."""
    return NodeConfig(
        name=name,
        target=target or f"dummy.{name}",
        execution=execution,
        resources=None,
        **kwargs,
    )


def _graph(*nodes: NodeConfig, start=None):
    """Build a graph from nodes, starting at the first one by default."""
    return ResearchGraph(
        name="g",
        version=1,
        start=start or nodes[0].name,
        nodes={node.name: node for node in nodes},
    )


class _StaticAgent:
    """Agent returning one fixed structured reply."""

    def __init__(self, structured=None, status="success"):
        self.structured = structured or {}
        self.status = status
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append((request, artifact_dir))
        return AgentResponse(
            status=self.status, message="ok", content="ok", structured=self.structured
        )


class _FakeAgent:
    """Agent returning queued responses and recording every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append((request, artifact_dir))
        return self.responses.pop(0)


class _FakeScheduler:
    """Stand-in for the runtime with the few hooks the stages use."""

    def __init__(self, stop=False, on_check=None, interval=0.0):
        self.study_id = STUDY
        self.stop = stop
        self.on_check = on_check
        self.interval = interval
        self.checks = []

    def should_stop(self):
        return self.stop

    def get_gpu_monitor_interval_sec(self):
        return self.interval

    def _maybe_check_keypoints(self, trial_id):
        self.checks.append(trial_id)
        if self.on_check:
            self.on_check(trial_id)


def _proposal(patch=None, **extra):
    """Build a schema-shaped successful propose reply."""
    structured = {
        "rationale": "try it",
        "config_patches": {
            "training": [{"key": k, "value": v} for k, v in (patch or {}).items()]
        },
        "expected_effect": "better",
        "risk": "low",
        "extra_stages": [],
    }
    structured.update(extra)
    return AgentResponse(
        status="success",
        message="ok",
        content="",
        structured=structured,
        thread_id="thread-1",
    )


def _debug_reply(training=(), inference=(), **extra):
    """Build a schema-shaped successful debug reply."""
    structured = {
        "root_cause": "bad lr",
        "fix_strategy": "lower lr",
        "files_modified": [],
        "config_patches": {
            "training": [{"key": k, "value": v} for k, v in dict(training).items()],
            "inference": [{"key": k, "value": v} for k, v in dict(inference).items()],
        },
    }
    structured.update(extra)
    return AgentResponse(
        status="success", message="ok", content="", structured=structured
    )


def _failure():
    """Build a failed agent response."""
    return AgentResponse(status="failure", message="boom", content="")


def _study_config(**atlas):
    """Build a study config with the common keys, merged with ``atlas``."""
    base = {
        "study_name": STUDY,
        "metric": {"name": "wer", "mode": "min"},
        "budget": {"max_trials": 5, "max_parallel_trials": 2, "max_failures": 3},
        "submission": {"resources": {"gpus": 1}},
        "agent": {},
    }
    for key, value in atlas.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return OmegaConf.create({"atlas": base})


def _context(tmp_path, *, trial=None, atlas=None, agent=None, state=None):
    """Build a StageContext stand-in backed by a real StateStore."""
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "recipe"
    recipe_dir.mkdir(exist_ok=True)
    state = state or StateStore(study_dir)
    state.create_or_load_study(STUDY, study_dir)
    if trial is not None:
        state.create_trial(trial)
    trial_dir = study_dir / "trials" / (trial.trial_id if trial else "none")
    trial_dir.mkdir(parents=True, exist_ok=True)
    base = {"metric": {"name": "wer", "mode": "min", "extraction": []}}
    base.update(atlas or {})
    return SimpleNamespace(
        config=OmegaConf.create({"atlas": base}),
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        current_trial=trial,
        state=state,
        agent=agent,
        scheduler=SimpleNamespace(study_id=STUDY, should_stop=lambda: False),
        logger=logging.getLogger("test_atlas"),
        get_trial_dir=lambda: trial_dir,
        get_artifact_dir=lambda: study_dir / "node_runs" / "run",
    )


def _make_runtime(tmp_path: Path, graph: ResearchGraph, agent=None, **atlas):
    """Build a runtime over a fresh study directory and state store."""
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "recipe"
    study_dir.mkdir(parents=True, exist_ok=True)
    recipe_dir.mkdir(parents=True, exist_ok=True)
    state = StateStore(study_dir)
    state.create_or_load_study(STUDY, study_dir)
    return AtlasGraphRuntime(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        config=_study_config(**atlas),
        graph=graph,
        state=state,
        agent=agent or _StaticAgent(),
        trial_resources_default=Resources(gpus=1),
    )


class RecipeEnv:
    """A tiny recipe, study directory, state store and ``StageContext`` factory."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.recipe = tmp_path / "egs3" / "corpus" / "esp2_asr"
        (self.recipe / "conf").mkdir(parents=True)
        (self.recipe / "conf" / "training.yaml").write_text(TRAINING_YAML)
        (self.recipe / "conf" / "inference.yaml").write_text(INFERENCE_YAML)
        (self.recipe / "conf" / "metrics.yaml").write_text(METRICS_YAML)
        self.study_dir = tmp_path / "study"
        (self.study_dir / "knowledge").mkdir(parents=True)
        (self.study_dir / "program.md").write_text("Minimize WER.")
        self.state = StateStore(self.study_dir)
        self.state.create_or_load_study(STUDY, self.study_dir)
        from espnet3.bin.atlas.stages import recipe_configs

        monkeypatch.setattr(
            recipe_configs,
            "load_and_merge_config",
            lambda path, **_: OmegaConf.load(path),
        )

    def make(
        self,
        agent=None,
        scheduler=None,
        trial=None,
        atlas=None,
        gpu=False,
        attempt_id="attempt_000001",
    ):
        """Build a ``StageContext`` for this recipe with the common study config."""
        atlas_cfg = {
            "application": "hyperparameter_search",
            "metric": {"name": "wer"},
            "search_space": {},
            "recipe": {
                "training_config": "conf/training.yaml",
                "inference_config": "conf/inference.yaml",
                "metrics_config": "conf/metrics.yaml",
            },
            "trial": {"max_attempts": 3, "timeout_sec": 10},
        }
        for key, value in (atlas or {}).items():
            if isinstance(value, dict) and isinstance(atlas_cfg.get(key), dict):
                atlas_cfg[key].update(value)
            else:
                atlas_cfg[key] = value
        return StageContext(
            study_dir=self.study_dir,
            recipe_dir=self.recipe,
            node_name="node",
            run_id="run_1",
            attempt_id=attempt_id,
            graph=None,
            config=OmegaConf.create({"atlas": atlas_cfg}),
            state=self.state,
            agent=agent,
            logger=logging.getLogger("test_trials"),
            scheduler=scheduler or _FakeScheduler(),
            current_trial=trial,
            gpu_self_controller=gpu,
        )

    def propose(self, patch=None, **kwargs):
        """Run propose once; return the result, context and agent."""
        from espnet3.bin.atlas.stages.propose_trial import ProposeTrialStage

        agent = _FakeAgent(_proposal(patch or {"optimizer.lr": 0.001}))
        context = self.make(agent=agent, **kwargs)
        return ProposeTrialStage().run(context), context, agent
