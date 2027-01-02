"""Tests for the generic SkillStage."""

from __future__ import annotations

import json
import logging

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import StageContext, Trial
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.stages.skill import SkillStage, build_reply_schema
from test.espnet3.bin.atlas._helpers import (
    STUDY,
    FakeScheduler,
    StaticAgent,
    make_graph,
    make_node,
    make_trial,
    packaged_graph,
)


class RecordingState:
    """State double that only records trial updates."""

    def __init__(self):
        self.updates = []

    def update_trial(self, trial):
        self.updates.append(trial)


def _stage_context(tmp_path, *, node, agent, trial=None, state=None):
    """Construct the context consumed by SkillStage."""
    recipe_dir = tmp_path / "recipe"
    recipe_dir.mkdir(exist_ok=True)
    study_dir = tmp_path / "study"
    study_dir.mkdir(exist_ok=True)
    return StageContext(
        study_dir=study_dir,
        recipe_dir=recipe_dir,
        node_name=node.name,
        run_id="run",
        attempt_id="attempt_000000",
        graph=make_graph(node),
        config=OmegaConf.create({"atlas": {"code_edit": {}}}),
        state=state or RecordingState(),
        agent=agent,
        logger=logging.getLogger("test"),
        scheduler=FakeScheduler(),
        current_trial=trial,
    )


def test_skill_stage_writes_output_and_only_updates_allowed_trial_fields(tmp_path):
    """Persist the requested output and protect trial identity fields."""
    node = make_node(
        "analyze",
        skill="atlas_hyperparameter_search_analyze",
        output_file="reports/{trial_id}.md",
        output_key="report",
        trial_update_keys=["score", "trial_id"],
    )
    trial = Trial(trial_id="trial_000001", study_id=STUDY, status="proposed")
    state = RecordingState()
    agent = StaticAgent(
        {
            "status": "success",
            "message": "done",
            "report": "# Result\n",
            "score": 0.2,
            "trial_id": "x",
        },
        thread_id="thread-1",
    )
    context = _stage_context(tmp_path, node=node, agent=agent, trial=trial, state=state)

    result = SkillStage().run(context)

    report_path = tmp_path / "study" / "reports" / "trial_000001.md"
    assert result.status == "success"
    assert report_path.read_text(encoding="utf-8") == "# Result\n"
    assert result.artifacts["report"] == str(report_path)
    assert (trial.trial_id, trial.score, trial.codex_thread_id) == (
        "trial_000001",
        0.2,
        "thread-1",
    )
    assert state.updates == [trial]
    request, artifact_dir = agent.requests[0]
    assert artifact_dir == tmp_path / "study" / "trials" / "trial_000001" / node.skill
    assert request.allowed_actions == ["read_only"]
    current_trial = json.loads(request.context_files["current_trial"])
    assert current_trial["trial_id"] == "trial_000001"


def test_skill_stage_rejects_output_path_escape_before_agent_call(tmp_path):
    class UnexpectedAgent:
        def run(self, request, artifact_dir=None):
            pytest.fail("agent must not run for an unsafe output path")

    node = make_node("analyze", skill="analysis", output_file="../outside.md")
    context = _stage_context(tmp_path, node=node, agent=UnexpectedAgent())
    result = SkillStage().run(context)
    assert result.status == "failure" and "stay in study_dir" in result.message


def test_skill_stage_fails_or_writes_its_fallback_when_the_agent_fails(tmp_path):
    """Fail the node, or write the configured fallback, after an agent failure."""
    node = make_node(
        "analyze",
        skill="analysis",
        output_file="reports/result.md",
        output_key="report",
    )
    failed_agent = StaticAgent(status="failure", message="boom")
    failed = SkillStage().run(_stage_context(tmp_path, node=node, agent=failed_agent))
    assert (failed.status, failed.message) == ("failure", "boom")

    node.fallback_output = "Fallback report\n"
    fallback = SkillStage().run(_stage_context(tmp_path, node=node, agent=failed_agent))
    assert fallback.status == "terminal"
    report = tmp_path / "study" / "reports" / "result.md"
    assert report.read_text() == "Fallback report\n"

    # The packaged research_context node leaves a knowledge pack the same way.
    research = packaged_graph().nodes["research_context"]
    result = SkillStage().run(
        _stage_context(tmp_path, node=research, agent=failed_agent)
    )
    pack = tmp_path / "study" / "knowledge" / "knowledge_pack.md"
    assert result.status == "terminal"
    assert pack.read_text(encoding="utf-8").startswith("# Knowledge Pack")


def test_reply_schema_is_closed_and_takes_its_status_from_the_node_routes():
    node = make_node(
        "reflect",
        output_schema={"reflection": {"type": "string"}},
        on={"continue": "a", "done": "b", "failure": "a"},
    )
    schema = build_reply_schema(node)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["status", "message", "reflection"]
    assert schema["properties"]["status"]["enum"] == ["continue", "done", "failure"]
    node.on = {}
    assert build_reply_schema(node)["properties"]["status"]["enum"] == ["terminal"]


def test_skill_stage_appends_instead_of_replacing_when_asked(tmp_path):
    """Keep the existing pack and add the agent's entry after a blank line."""
    node = make_node(
        "update_knowledge",
        skill="atlas_hyperparameter_search_update_knowledge",
        output_file="knowledge/knowledge_pack.md",
        output_key="entry",
        output_append=True,
    )
    agent = StaticAgent(
        {"status": "success", "message": "", "entry": "## Trial 2\n- ok\n"}
    )
    context = _stage_context(tmp_path, node=node, agent=agent)
    pack = tmp_path / "study" / "knowledge" / "knowledge_pack.md"
    pack.parent.mkdir(parents=True)
    pack.write_text("# Pack\n\n## Trial 1\n- first\n", encoding="utf-8")

    result = SkillStage().run(context)

    assert result.status == "success"
    expected = "# Pack\n\n## Trial 1\n- first\n\n## Trial 2\n- ok\n"
    assert pack.read_text(encoding="utf-8") == expected


def test_skill_stage_serializes_trial_with_path_fields(tmp_path):
    """A trial whose ``resolved_config_path`` is a ``Path`` serializes cleanly."""
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    (study_dir / "program.md").write_text("goal\n", encoding="utf-8")
    config_path = study_dir / "trials" / "trial_001" / "resolved_training_config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("lr: 0.001\n", encoding="utf-8")
    trial = make_trial(
        "trial_001", score=0.15, status="completed", resolved_config_path=config_path
    )
    state = StateStore(study_dir)
    state.create_or_load_study(STUDY, study_dir)
    state.create_trial(trial)
    node = make_node(
        "reflect",
        target="espnet3.bin.atlas.stages.skill.SkillStage",
        skill="atlas_hyperparameter_search_reflect",
        output_schema={"reflection": {"type": "string"}},
    )
    agent = StaticAgent({"status": "continue", "message": "ok", "reflection": "ok"})
    context = _stage_context(tmp_path, node=node, agent=agent, trial=trial, state=state)

    assert SkillStage().run(context).status == "continue"
    request, _ = agent.requests[0]
    current_trial = json.loads(request.context_files["current_trial"])
    assert current_trial["resolved_config_path"] == str(config_path)
    assert request.context_files["program"] == str(study_dir / "program.md")


def test_skill_stage_requires_a_graph_skill(tmp_path):
    node = make_node("plain")
    context = _stage_context(tmp_path, node=node, agent=StaticAgent())
    result = SkillStage().run(context)
    assert result.status == "failure" and "requires a graph skill" in result.message
