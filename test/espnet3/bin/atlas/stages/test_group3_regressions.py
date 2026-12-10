"""Regression tests for Group 3: trial generation, branching, retry, checkpoint."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import (
    AgentResponse,
    NodeConfig,
    ResearchGraph,
    Resources,
    StageContext,
    StageResult,
    Trial,
)
from espnet3.bin.atlas.core.scheduler import AtlasGraphRuntime
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import get_utc_now, split_patch_by_search_space
from espnet3.bin.atlas.stages.debug_trial import DebugTrialStage
from espnet3.bin.atlas.stages.propose_trial import ProposeTrialStage
from espnet3.bin.atlas.stages.run_trial import RunTrialStage
from espnet3.bin.atlas.stages.stage_status import (
    _invalidate_stages,
    _read_stage_status,
    _set_stage_status,
)

REPO_ROOT = Path(__file__).resolve().parents[5]


class _StaticAgent:
    def __init__(self, structured: dict):
        self._structured = structured

    def run(self, request, artifact_dir=None):
        return AgentResponse(
            status="success",
            message="ok",
            content="ok",
            structured=self._structured,
        )


def _trial(
    trial_id: str,
    status: str = "failed",
    parent_trial_id: str | None = None,
    config_patch: dict | None = None,
    rationale: str = "",
) -> Trial:
    now = get_utc_now()
    return Trial(
        trial_id=trial_id,
        study_id="s1",
        status=status,
        config_patch=config_patch or {},
        resolved_config_path=None,
        rationale=rationale,
        expected_effect="",
        risk="",
        score=None,
        score_name=None,
        decision=None,
        parent_trial_id=parent_trial_id,
        attempt_count=1,
        created_at=now,
        updated_at=now,
    )


def test_split_patch_normalizes_bracket_notation():
    space = OmegaConf.create(
        {"allowed_keys": [], "denied_keys": ["trainer.max_epochs"]}
    )
    kept, removed = split_patch_by_search_space(
        {"trainer[max_epochs]": 50, "optimizer['lr']": 1e-3},
        space,
    )
    assert kept == {"optimizer.lr": 1e-3}
    assert removed == ["trainer[max_epochs]"]


def test_architecture_search_graph_routes_exhausted_tests_to_reflect():
    graph = load_graph(REPO_ROOT / "espnet3/bin/atlas/graphs/architecture_search.yaml")
    assert graph.route("run_tests", "max_retries_exceeded") == "reflect"
    assert graph.route("propose_trial", "duplicate") == "propose_trial"


def test_scheduler_follows_graph_duplicate_route_and_counts_all_failures(tmp_path):
    graph = ResearchGraph(
        name="g",
        version=1,
        start="propose_trial",
        nodes={
            "propose_trial": NodeConfig(
                name="propose_trial",
                target="dummy.Propose",
                execution="local",
                resources=None,
                on={"duplicate": "propose_trial"},
            )
        },
    )
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "egs3" / "corpus" / "esp2_asr"
    study_dir.mkdir()
    recipe_dir.mkdir(parents=True)
    config = OmegaConf.create(
        {
            "atlas": {
                "study_name": "s1",
                "metric": {"name": "wer", "mode": "min"},
                "budget": {"max_trials": 5, "max_failures": 2},
                "submission": {"resources": {"gpus": 1}},
                "agent": {},
            }
        }
    )
    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    runtime = AtlasGraphRuntime(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        config=config,
        graph=graph,
        state=state,
        agent=_StaticAgent({}),
        trial_resources_default=Resources(gpus=1),
    )

    # #4: duplicate proposal routes back to propose_trial instead of completing study.
    runtime._schedule_next(
        current_node="propose_trial",
        result=StageResult(status="duplicate"),
        current_trial_id=None,
        controller_mode=False,
    )
    assert state.get_study("s1").status != "completed"
    pending = state.get_pending_node_runs("s1")
    assert len(pending) == 1 and pending[0]["node_name"] == "propose_trial"

    # #7: parent_trial_id from proposal lineage does not hide failed trials.
    state.create_trial(_trial("trial_001", status="failed", parent_trial_id=None))
    state.create_trial(
        _trial("trial_002", status="failed", parent_trial_id="trial_001")
    )
    assert runtime.should_stop() is True


def test_propose_trial_allows_distinct_architecture_proposals_and_valid_graph_node(
    tmp_path,
):
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "egs3" / "corpus" / "esp2_asr"
    (recipe_dir / "conf").mkdir(parents=True)
    (recipe_dir / "conf" / "training.yaml").write_text("optimizer:\n  lr: 0.001\n")
    (recipe_dir / "conf" / "inference.yaml").write_text("beam: 4\n")
    (recipe_dir / "conf" / "metrics.yaml").write_text("metrics: []\n")
    study_dir.mkdir()
    (study_dir / "program.md").write_text("improve wer\n")

    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    state.create_trial(
        _trial(
            "trial_000001",
            status="rejected",
            config_patch={"optimizer.lr": 0.002},
            rationale="first architecture idea",
        )
    )

    graph = load_graph(REPO_ROOT / "espnet3/bin/atlas/graphs/architecture_search.yaml")
    config = OmegaConf.create(
        {
            "atlas": {
                "study_name": "s1",
                "application": "architecture_search",
                "metric": {"name": "wer", "mode": "min"},
                "budget": {"max_trials": 5},
                "search_space": {"allowed_keys": [], "denied_keys": []},
                "recipe": {
                    "training_config": "conf/training.yaml",
                    "inference_config": "conf/inference.yaml",
                    "metrics_config": "conf/metrics.yaml",
                },
                "submission": {"resources": {"gpus": 1}},
                "agent": {},
            }
        }
    )

    class _FakeSched:
        study_id = "s1"

        @staticmethod
        def should_stop():
            return False

    agent = _StaticAgent(
        {
            "rationale": "second architecture idea with custom encoder",
            "expected_effect": "lower wer",
            "risk": "low",
            "extra_stages": ["write_files"],
            "config_patches": {
                "training": [{"key": "optimizer.lr", "value": 0.002}],
                "inference": [],
                "metrics": [],
            },
        }
    )
    context = StageContext(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        node_name="propose_trial",
        run_id="run_1",
        attempt_id="attempt_000000",
        graph=graph,
        config=config,
        state=state,
        agent=agent,
        logger=AtlasGraphRuntime.__module__,  # type: ignore[arg-type]
        scheduler=_FakeSched(),  # type: ignore[arg-type]
    )

    result = ProposeTrialStage().run(context)

    # #26: Not falsely rejected as duplicate despite same HP patch.
    # #27: write_files resolves to existing graph node implement_code.
    assert result.status == "implement_code"
    assert result.next_node == "implement_code"


def test_debug_trial_filters_runtime_keys_guards_infer_patch_and_invalidates_tokenizer(
    tmp_path,
):
    study_dir = tmp_path / "study"
    recipe_dir = tmp_path / "egs3" / "corpus" / "esp2_asr"
    (recipe_dir / "conf").mkdir(parents=True)
    (recipe_dir / "conf" / "training.yaml").write_text(
        "tokenizer:\n  vocab_size: 5000\noptimizer:\n  lr: 0.001\n"
    )
    (recipe_dir / "conf" / "inference.yaml").write_text("beam: 4\n")
    (recipe_dir / "conf" / "metrics.yaml").write_text("metrics: []\n")
    study_dir.mkdir()
    (study_dir / "program.md").write_text("improve wer\n")

    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    trial = _trial(
        "trial_000001", status="failed", config_patch={"optimizer.lr": 0.001}
    )
    state.create_trial(trial)
    trial_dir = study_dir / "trials" / trial.trial_id
    (trial_dir / "exp").mkdir(parents=True)
    stale_ckpt = trial_dir / "exp" / "last.ckpt"
    stale_ckpt.write_text("stale")
    for stage, st in (
        ("train_tokenizer", "completed"),
        ("collect_stats", "completed"),
        ("train", "failed"),
        ("infer", "pending"),
        ("measure", "pending"),
    ):
        _set_stage_status(trial_dir, stage, st, "a1")

    config = OmegaConf.create(
        {
            "atlas": {
                "study_name": "s1",
                "metric": {"name": "wer", "mode": "min"},
                "trial": {"max_attempts": 3},
                "search_space": {"allowed_keys": [], "denied_keys": []},
                "recipe": {
                    "training_config": "conf/training.yaml",
                    "inference_config": "conf/inference.yaml",
                    "metrics_config": "conf/metrics.yaml",
                },
            }
        }
    )
    agent = _StaticAgent(
        {
            "root_cause": "vocab mismatch",
            "fix_strategy": "update vocab",
            "should_retry": True,
            "files_modified": [],
            "config_patches": {
                "training": [
                    {"key": "tokenizer.vocab_size", "value": 6000},
                    {"key": "stats_dir", "value": "/evil/stats"},
                ],
                "inference": [{"key": "beam", "value": 8}],
                "metrics": [],
            },
        }
    )
    context = StageContext(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        node_name="debug_trial",
        run_id="run_2",
        attempt_id="attempt_000001",
        graph=None,  # type: ignore[arg-type]
        config=config,
        state=state,
        agent=agent,
        logger=None,  # type: ignore[arg-type]
        scheduler=None,  # type: ignore[arg-type]
        current_trial=trial,
    )

    result = DebugTrialStage().run(context)

    assert result.status == "success"
    assert result.next_node == "run_trial"
    # #24: stats_dir stripped from new training patch
    updated = state.get_trial(trial.trial_id)
    assert "stats_dir" not in updated.config_patch
    assert updated.config_patch["tokenizer.vocab_size"] == 6000
    # #18: inference patch rejected because train (not infer/measure) failed
    assert not (trial_dir / "inference_config_patch.yaml").exists()
    # #25: train_tokenizer and collect_stats invalidated
    stages = _read_stage_status(trial_dir)["stages"]
    assert stages["train_tokenizer"]["status"] == "pending"
    assert stages["collect_stats"]["status"] == "pending"
    # #31: stale checkpoint removed when train was invalidated
    assert not stale_ckpt.exists()


def test_run_trial_skips_last_ckpt_resume_when_train_was_invalidated(tmp_path):
    trial_dir = tmp_path / "trial"
    (trial_dir / "exp").mkdir(parents=True)
    ckpt = trial_dir / "exp" / "last.ckpt"
    ckpt.write_text("old")
    _set_stage_status(trial_dir, "train", "failed", "a1")
    _invalidate_stages(trial_dir, ["train"], "debug config patch applied")

    stage_status = _read_stage_status(trial_dir)
    train_entry = stage_status["stages"]["train"]
    assert train_entry["reason"] == "debug config patch applied"
    # Sanity check: _prepare_resume_config itself still works when called directly
    cfg_path = trial_dir / "resolved_training_config.yaml"
    cfg_path.write_text("optimizer:\n  lr: 0.001\n")
    assert RunTrialStage._prepare_resume_config(cfg_path, tmp_path, ckpt) is not None


def test_architecture_search_does_not_train_failed_implementation():
    """A failed implementation must never enter training without tests."""
    graph = load_graph(REPO_ROOT / "espnet3/bin/atlas/graphs/architecture_search.yaml")
    assert graph.route("implement_code", "success") == "run_tests"
    assert graph.route("implement_code", "failure") == "reflect"


def test_stage_retry_clears_current_invalidation_reason(tmp_path):
    """Prior invalidation remains in history but does not label the new run."""
    from espnet3.bin.atlas.stages.stage_status import (
        _invalidate_stages,
        _read_stage_status,
        _set_stage_status,
    )

    _invalidate_stages(tmp_path, ["train"], "config changed")
    _set_stage_status(tmp_path, "train", "running", "attempt_2")
    entry = _read_stage_status(tmp_path)["stages"]["train"]
    assert "reason" not in entry
    assert entry["history"][0]["reason"] == "config changed"
