"""Tests for the generic SkillStage."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import AgentResponse, StageContext, Trial
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.stages.skill import SkillStage, build_reply_schema
from test.espnet3.bin.atlas._helpers import STUDY, _graph, _node, _trial, packaged_graph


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
        graph=_graph(node),
        config=OmegaConf.create({"atlas": {"code_edit": {}}}),
        state=state or SimpleNamespace(update_trial=lambda _: None),
        agent=agent,
        logger=logging.getLogger("test"),
        scheduler=SimpleNamespace(should_stop=lambda: False, study_id=STUDY),
        current_trial=trial,
    )


def _agent(structured=None, status="success", message="boom", thread_id=None):
    """Build an agent double returning one fixed response."""

    class _Agent:
        def run(self, request, artifact_dir=None):
            self.request, self.artifact_dir = request, artifact_dir
            return AgentResponse(
                status=status,
                message=message,
                content="",
                thread_id=thread_id,
                structured=structured or {},
            )

    return _Agent()


def test_skill_stage_writes_output_and_only_updates_allowed_trial_fields(tmp_path):
    """Persist the requested output and protect trial identity fields."""
    node = _node(
        "analyze",
        skill="atlas_hyperparameter_search_analyze",
        output_file="reports/{trial_id}.md",
        output_key="report",
        trial_update_keys=["score", "trial_id"],
    )
    trial = Trial(trial_id="trial_000001", study_id=STUDY, status="proposed")
    updates = []
    agent = _agent(
        {
            "status": "success",
            "message": "done",
            "report": "# Result\n",
            "score": 0.2,
            "trial_id": "x",
        },
        thread_id="thread-1",
    )
    context = _stage_context(
        tmp_path,
        node=node,
        agent=agent,
        trial=trial,
        state=SimpleNamespace(update_trial=updates.append),
    )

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
    assert updates == [trial]
    assert (
        agent.artifact_dir
        == tmp_path / "study" / "trials" / "trial_000001" / node.skill
    )
    assert agent.request.allowed_actions == ["read_only"]
    assert (
        json.loads(agent.request.context_files["current_trial"])["trial_id"]
        == "trial_000001"
    )


def test_skill_stage_rejects_output_path_escape_before_agent_call(tmp_path):
    """Reject output paths escaping the study directory before execution."""

    class UnexpectedAgent:
        def run(self, request, artifact_dir=None):
            pytest.fail("agent must not run for an unsafe output path")

    node = _node("analyze", skill="analysis", output_file="../outside.md")
    result = SkillStage().run(
        _stage_context(tmp_path, node=node, agent=UnexpectedAgent())
    )
    assert result.status == "failure" and "stay in study_dir" in result.message


def test_skill_stage_writes_its_fallback_when_the_agent_fails(tmp_path):
    """Fail the node, or write the configured fallback, after an agent failure."""
    node = _node(
        "analyze",
        skill="analysis",
        output_file="reports/result.md",
        output_key="report",
    )
    failed = SkillStage().run(
        _stage_context(tmp_path, node=node, agent=_agent(status="failure"))
    )
    assert (failed.status, failed.message) == ("failure", "boom")

    node.fallback_output = "Fallback report\n"
    fallback = SkillStage().run(
        _stage_context(tmp_path, node=node, agent=_agent(status="failure"))
    )
    assert fallback.status == "terminal"
    assert (
        tmp_path / "study" / "reports" / "result.md"
    ).read_text() == "Fallback report\n"


def test_reply_schema_is_closed_and_takes_its_status_from_the_node_routes():
    node = _node(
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
    node = _node(
        "update_knowledge",
        skill="atlas_hyperparameter_search_update_knowledge",
        output_file="knowledge/knowledge_pack.md",
        output_key="entry",
        output_append=True,
    )
    agent = _agent({"status": "success", "message": "", "entry": "## Trial 2\n- ok\n"})
    context = _stage_context(tmp_path, node=node, agent=agent)
    pack = tmp_path / "study" / "knowledge" / "knowledge_pack.md"
    pack.parent.mkdir(parents=True)
    pack.write_text("# Pack\n\n## Trial 1\n- first\n", encoding="utf-8")

    result = SkillStage().run(context)

    assert result.status == "success"
    assert (
        pack.read_text(encoding="utf-8")
        == "# Pack\n\n## Trial 1\n- first\n\n## Trial 2\n- ok\n"
    )


def test_research_context_failure_still_leaves_a_knowledge_pack(tmp_path):
    node = packaged_graph().nodes["research_context"]
    context = _stage_context(tmp_path, node=node, agent=_agent(status="failure"))

    result = SkillStage().run(context)

    pack = tmp_path / "study" / "knowledge" / "knowledge_pack.md"
    assert result.status == "terminal"
    assert pack.read_text(encoding="utf-8").startswith("# Knowledge Pack")


def test_skill_stage_serializes_trial_with_path_fields(tmp_path):
    """A trial whose ``resolved_config_path`` is a ``Path`` serializes cleanly."""
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    (study_dir / "program.md").write_text("goal\n", encoding="utf-8")
    cfg_path = study_dir / "trials" / "trial_001" / "resolved_training_config.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("lr: 0.001\n", encoding="utf-8")
    trial = _trial(
        "trial_001", score=0.15, status="completed", resolved_config_path=cfg_path
    )
    state = StateStore(study_dir)
    state.create_or_load_study(STUDY, study_dir)
    state.create_trial(trial)
    node = _node(
        "reflect",
        target="espnet3.bin.atlas.stages.skill.SkillStage",
        skill="atlas_hyperparameter_search_reflect",
        output_schema={"reflection": {"type": "string"}},
    )
    agent = _agent({"status": "continue", "message": "ok", "reflection": "ok"})
    context = _stage_context(tmp_path, node=node, agent=agent, trial=trial, state=state)

    assert SkillStage().run(context).status == "continue"
    assert json.loads(agent.request.context_files["current_trial"])[
        "resolved_config_path"
    ] == str(cfg_path)
    assert agent.request.objective == "goal\n"
