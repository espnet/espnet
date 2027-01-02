"""Builders and doubles shared by the Atlas tests."""

from __future__ import annotations

import logging
from importlib import resources
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core import scheduler as scheduler_module
from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import (
    AgentResponse,
    JobRecord,
    NodeConfig,
    ResearchGraph,
    Resources,
    StageContext,
    StageResult,
    Trial,
)
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.stages import trial_configs

STUDY = "study"
NOW = "2020-01-01T00:00:00+00:00"
PROPOSE_SKILL = "atlas_hyperparameter_search_propose_trial"
DEBUG_SKILL = "atlas_hyperparameter_search_debug_trial"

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


def packaged_graph(name="hyperparameter_search") -> ResearchGraph:
    """Load a packaged graph YAML."""
    resource = resources.files("espnet3.bin.atlas").joinpath("graphs", f"{name}.yaml")
    with resources.as_file(resource) as path:
        return load_graph(Path(path))


def load_yaml(path):
    """Load a YAML file as plain containers."""
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def make_trial(trial_id="trial_000001", score=None, score_name="wer", **fields):
    """Build a minimal trial; any field can be overridden."""
    values = {"status": "proposed", "score": score, "score_name": score_name, **fields}
    return Trial(trial_id=trial_id, study_id=STUDY, **values)


def make_job(job_id="job_1", status="running", job_type="trial", **fields):
    """Build a minimal job record; any field can be overridden."""
    values = dict(
        job_id=job_id,
        study_id=STUDY,
        status=status,
        job_type=job_type,
        backend="local",
        external_id=f"ext_{job_id}",
        command_json="{}",
        created_at=NOW,
        updated_at=NOW,
    )
    values.update(fields)
    return JobRecord(**values)


def make_node(name, execution="local", target=None, **fields):
    """Build a graph node config."""
    return NodeConfig(
        name=name,
        target=target or f"dummy.{name}",
        execution=execution,
        resources=None,
        **fields,
    )


def make_graph(*nodes: NodeConfig, start=None):
    """Build a graph from nodes, starting at the first one by default."""
    return ResearchGraph(
        name="g",
        version=1,
        start=start or nodes[0].name,
        nodes={node.name: node for node in nodes},
    )


class StaticAgent:
    """Agent returning one fixed structured reply and recording every request."""

    def __init__(self, structured=None, status="success", message="ok", thread_id=None):
        self.structured = structured or {}
        self.status = status
        self.message = message
        self.thread_id = thread_id
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append((request, artifact_dir))
        return AgentResponse(
            status=self.status,
            message=self.message,
            content="",
            structured=self.structured,
            thread_id=self.thread_id,
        )


class QueuedAgent:
    """Agent returning queued responses and recording every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append((request, artifact_dir))
        return self.responses.pop(0)


class FakeScheduler:
    """Stand-in for the runtime with the few hooks the stages use."""

    def __init__(self, stop=False, on_check=None, interval=0.0, state=None):
        self.study_id = STUDY
        self.stop = stop
        self.on_check = on_check
        self.interval = interval
        self.state = state
        self.checks = []

    def should_stop(self):
        return self.stop

    def _maybe_check_keypoints(self, trial_id, is_still_running=None):
        self.checks.append(trial_id)
        if self.on_check:
            self.on_check(trial_id)

    def run_trial_commands(self, trial_id, commands, cwd, timeout=None):
        """Mirror ``AtlasGraphRuntime.run_trial_commands`` over the real supervisor."""

        def on_poll(is_running):
            try:
                self._maybe_check_keypoints(trial_id, is_still_running=is_running)
            except Exception:  # noqa: BLE001
                pass
            if self.state is None:
                return False
            return self.state.get_trial(trial_id).status == "early_stopped"

        return scheduler_module.run_supervised(
            commands, cwd, timeout, on_poll, self.interval
        )


def reply(status="success", message="ok", thread_id=None, **fields):
    """Build a successful skill reply carrying the node's status and message."""
    return AgentResponse(
        status="success",
        message="ok",
        content="",
        structured={"status": status, "message": message, **fields},
        thread_id=thread_id,
    )


def proposal(patch=None, **extra):
    """Build a schema-shaped successful propose reply."""
    pairs = [{"key": key, "value": value} for key, value in (patch or {}).items()]
    fields = {
        "rationale": "try it",
        "config_patches": {"training": pairs},
        "expected_effect": "better",
        "risk": "low",
        "extra_stages": [],
        **extra,
    }
    return reply(thread_id="thread-1", **fields)


def debug_reply(training=(), inference=(), **extra):
    """Build a schema-shaped successful debug reply."""

    def pairs(items):
        return [{"key": key, "value": value} for key, value in dict(items).items()]

    fields = {
        "root_cause": "bad lr",
        "fix_strategy": "lower lr",
        "files_modified": [],
        "config_patches": {"training": pairs(training), "inference": pairs(inference)},
        **extra,
    }
    return reply(**fields)


def failure():
    """Build a failed agent response."""
    return AgentResponse(status="failure", message="boom", content="")


def study_config(**atlas):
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


def make_context(tmp_path, *, trial=None, atlas=None, agent=None, state=None):
    """Build a ``StageContext`` backed by a real StateStore."""
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "recipe"
    recipe_dir.mkdir(exist_ok=True)
    state = state or StateStore(study_dir)
    state.create_or_load_study(STUDY, study_dir)
    if trial is not None:
        state.create_trial(trial)
        (study_dir / "trials" / trial.trial_id).mkdir(parents=True, exist_ok=True)
    base = {"metric": {"name": "wer", "mode": "min", "extraction": []}}
    base.update(atlas or {})
    return StageContext(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        node_name="node",
        run_id="run",
        attempt_id="attempt_000000",
        graph=None,
        config=OmegaConf.create({"atlas": base}),
        state=state,
        agent=agent,
        logger=logging.getLogger("test_atlas"),
        scheduler=FakeScheduler(state=state),
        current_trial=trial,
    )


def make_runtime(tmp_path: Path, graph: ResearchGraph, agent=None, **atlas):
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
        config=study_config(**atlas),
        graph=graph,
        state=state,
        agent=agent or StaticAgent(),
        trial_resources_default=Resources(gpus=1),
    )


def _load_config_without_template(path, **_):
    """Stand-in for ``load_and_merge_config`` that skips the TEMPLATE merge."""
    return OmegaConf.load(path)


class RecipeEnv:
    """A tiny recipe, study directory, state store and ``StageContext`` factory."""

    graph = packaged_graph()

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path = tmp_path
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
        monkeypatch.setattr(
            trial_configs, "load_and_merge_config", _load_config_without_template
        )

    def trial_dir(self, trial_id="trial_000001") -> Path:
        """Return the directory of ``trial_id``."""
        return self.study_dir / "trials" / trial_id

    def make(
        self,
        agent=None,
        scheduler=None,
        trial=None,
        atlas=None,
        node_name="propose_trial",
        attempt_id="attempt_000001",
    ):
        """Build a ``StageContext`` for this recipe with the common study config."""
        atlas_config = {
            "application": "hyperparameter_search",
            "metric": {"name": "wer", "mode": "min"},
            "search_space": {},
            "recipe": {
                "training_config": "conf/training.yaml",
                "inference_config": "conf/inference.yaml",
                "metrics_config": "conf/metrics.yaml",
            },
            "trial": {"max_attempts": 3, "timeout_sec": 10},
        }
        for key, value in (atlas or {}).items():
            if isinstance(value, dict) and isinstance(atlas_config.get(key), dict):
                atlas_config[key].update(value)
            else:
                atlas_config[key] = value
        scheduler = scheduler or FakeScheduler()
        if getattr(scheduler, "state", None) is None:
            scheduler.state = self.state
        return StageContext(
            study_dir=self.study_dir,
            recipe_dir=self.recipe,
            node_name=node_name,
            run_id="run_1",
            attempt_id=attempt_id,
            graph=self.graph,
            config=OmegaConf.create({"atlas": atlas_config}),
            state=self.state,
            agent=agent,
            logger=logging.getLogger("test_trials"),
            scheduler=scheduler,
            current_trial=trial,
        )

    def propose(self, patch=None, **kwargs):
        """Run propose once; return the result, context and agent."""
        from espnet3.bin.atlas.stages.propose_trial import ProposeTrialStage

        agent = QueuedAgent(proposal(patch or {"optimizer.lr": 0.001}))
        context = self.make(agent=agent, node_name="propose_trial", **kwargs)
        return ProposeTrialStage().run(context), context, agent

    def failed_trial(self, failed_stage="train", attempt_count=1):
        """Propose a trial, mark it failed and record the failed run; return it."""
        self.propose({"optimizer.lr": 0.001})
        trial = self.state.get_trial("trial_000001")
        trial.status, trial.attempt_count = "failed", attempt_count
        self.state.update_trial(trial)
        if failed_stage:
            self.record_run_trial(trial.trial_id, failed_stage)
        return trial

    def record_run_trial(self, trial_id, failed_stage=None):
        """Record a finished ``run_trial`` node run, failed at ``failed_stage``."""
        run_id = f"run_{trial_id}_{failed_stage or 'ok'}"
        self.state.create_node_run(run_id, STUDY, "run_trial", trial_id=trial_id)
        self.state.begin_node_run(run_id)
        if failed_stage:
            result = StageResult(
                status="failure", payload={"failed_stage": failed_stage}
            )
        else:
            result = StageResult(status="success")
        self.state.finish_node_run(run_id, result)
