"""Regression tests for Group 5: result and state file integrity."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.models import (
    AgentResponse,
    NodeConfig,
    ResearchGraph,
    StageContext,
    StageResult,
    Trial,
)
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.utils import get_utc_now
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.collect_result import (
    _extract_from_pattern,
    _resolve_primary_score,
)
from espnet3.bin.atlas.stages.select_best import SelectBestStage
from espnet3.bin.atlas.stages.skill import SkillStage


def _trial(
    trial_id: str,
    *,
    score: float | None = None,
    resolved_config_path: Path | None = None,
    rationale: str = "",
) -> Trial:
    now = get_utc_now()
    return Trial(
        trial_id=trial_id,
        study_id="s1",
        status="completed",
        config_patch={},
        resolved_config_path=resolved_config_path,
        rationale=rationale,
        expected_effect="",
        risk="",
        score=score,
        score_name="wer" if score is not None else None,
        decision="accepted" if score is not None else None,
        parent_trial_id=None,
        attempt_count=1,
        created_at=now,
        updated_at=now,
    )


def test_state_store_reads_cells_larger_than_default_csv_limit(tmp_path):
    """#14: StateStore raises csv.field_size_limit when reading large cells."""
    old_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(131072)
        state = StateStore(tmp_path / "study")
        state.create_or_load_study("s1", tmp_path / "study")
        huge_text = "x" * 200_000
        state.create_trial(_trial("trial_001", rationale=huge_text))

        restored = state.get_trial("trial_001")
        assert len(restored.rationale) == 200_000
    finally:
        csv.field_size_limit(old_limit)


def test_forced_stage_execution_invalidates_stale_success_marker(tmp_path):
    """#20: Forced re-execution that fails must not leave stale .stage_success.json."""

    class _ToggleStage(BaseStage):
        def __init__(self, outcomes):
            self._outcomes = iter(outcomes)

        def run(self, context) -> StageResult:
            return StageResult(status=next(self._outcomes))

    stage = _ToggleStage(["success", "failure", "success"])
    study_dir = tmp_path / "study"
    study_dir.mkdir()

    def make_ctx(force: bool):
        return StageContext(
            study_dir=study_dir,
            recipe_dir=tmp_path,
            node_name="n1",
            run_id="run_1",
            attempt_id="attempt_000000",
            graph=None,  # type: ignore[arg-type]
            config=OmegaConf.create({"force": force}),
            state=None,  # type: ignore[arg-type]
            agent=None,
            logger=None,  # type: ignore[arg-type]
            scheduler=None,  # type: ignore[arg-type]
        )

    assert stage.execute(make_ctx(force=False)).status == "success"
    assert stage.execute(make_ctx(force=True)).status == "failure"
    # Unforced re-run must NOT see the obsolete cached success marker.
    assert not (study_dir / "node_runs" / "run_1" / ".stage_success.json").exists()
    assert stage.execute(make_ctx(force=False)).status == "success"


def test_collect_result_parses_scientific_notation_and_rejects_non_finite(tmp_path):
    """#21 and #22: Parse exponent values and reject NaN/Inf primary scores."""
    log = tmp_path / "eval.log"
    log.write_text("loss: 1e-05\nother: -2.5E+02\n", encoding="utf-8")

    assert _extract_from_pattern(log, "loss: {value}") == pytest.approx(1e-5)
    assert _extract_from_pattern(log, "other: {value}") == pytest.approx(-250.0)

    with pytest.raises(AtlasError, match="must be finite"):
        _resolve_primary_score({"wer": "nan"}, "wer")
    with pytest.raises(AtlasError, match="must be finite"):
        _resolve_primary_score({"wer": float("inf")}, "wer")


def test_select_best_removes_stale_best_config_when_replacement_missing(tmp_path):
    """#32: Remove obsolete best_config.yaml if new best trial has no config file."""
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    cfg_a = study_dir / "trial_a.yaml"
    cfg_a.write_text("lr: 0.01\n", encoding="utf-8")

    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    state.create_trial(_trial("trial_a", score=0.20, resolved_config_path=cfg_a))

    ctx = StageContext(
        study_dir=study_dir,
        recipe_dir=tmp_path,
        node_name="select_best",
        run_id="run_1",
        attempt_id="attempt_000000",
        graph=None,  # type: ignore[arg-type]
        config=OmegaConf.create(
            {"atlas": {"study_name": "s1", "metric": {"name": "wer", "mode": "min"}}}
        ),
        state=state,
        agent=None,
        logger=None,  # type: ignore[arg-type]
        scheduler=SimpleNamespace(study_id="s1"),  # type: ignore[arg-type]
    )

    SelectBestStage().run(ctx)
    assert (study_dir / "best_config.yaml").read_text() == "lr: 0.01\n"

    # Better trial B has no resolved_config_path -> best_config.yaml must be removed.
    state.create_trial(_trial("trial_b", score=0.10, resolved_config_path=None))
    SelectBestStage().run(ctx)
    assert not (study_dir / "best_config.yaml").exists()


def test_skill_stage_serializes_trial_with_path_fields(tmp_path):
    """#33: Trial with Path resolved_config_path serializes cleanly in SkillStage."""
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    (study_dir / "program.md").write_text("goal\n", encoding="utf-8")
    cfg_path = study_dir / "trials" / "trial_001" / "resolved_training_config.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("lr: 0.001\n", encoding="utf-8")

    trial = _trial("trial_001", score=0.15, resolved_config_path=cfg_path)
    state = StateStore(study_dir)
    state.create_or_load_study("s1", study_dir)
    state.create_trial(trial)

    node = NodeConfig(
        name="reflect",
        target="espnet3.bin.atlas.stages.skill.SkillStage",
        execution="local",
        resources=None,
        skill="atlas_hyperparameter_search_reflect",
        output_schema={"reflection": {"type": "string"}},
    )
    graph = ResearchGraph(name="g", version=1, start="reflect", nodes={"reflect": node})
    captured = {}

    class _CaptureAgent:
        def run(self, request, artifact_dir=None):
            captured["current_trial"] = request.context_files["current_trial"]
            return AgentResponse(
                status="success",
                message="ok",
                content="done",
                structured={"status": "continue", "message": "ok", "reflection": "ok"},
            )

    ctx = StageContext(
        study_dir=study_dir,
        recipe_dir=tmp_path,
        node_name="reflect",
        run_id="run_1",
        attempt_id="attempt_000000",
        graph=graph,
        config=OmegaConf.create({"atlas": {"study_name": "s1"}}),
        state=state,
        agent=_CaptureAgent(),
        logger=None,  # type: ignore[arg-type]
        scheduler=SimpleNamespace(should_stop=lambda: False),  # type: ignore[arg-type]
        current_trial=trial,
    )

    result = SkillStage().run(ctx)
    assert result.status == "continue"
    parsed = json.loads(captured["current_trial"])
    assert parsed["resolved_config_path"] == str(cfg_path)
