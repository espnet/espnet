"""End-to-end Atlas CLI tests with a deterministic dummy agent."""

from __future__ import annotations

import csv
import json

from espnet3.bin.atlas import command
from espnet3.bin.atlas.core import InvalidAgentResponseError
from espnet3.bin.atlas.core.models import AgentResponse
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.main import main

STUDY = "integration-study"


class DummyCodingAgent:
    """Return a stable result while recording requests from the CLI runtime."""

    def __init__(self):
        self.requests = []

    def run(self, request, artifact_dir=None):
        self.requests.append((request, artifact_dir))
        return AgentResponse(
            status="success",
            message="dummy analysis complete",
            content="",
            thread_id="dummy-session",
            structured={
                "status": "terminal",
                "message": "study finished",
                "summary": "integration passed",
                "report": "# Dummy report\n",
            },
        )


class InvalidReplyAgent:
    """Fail the way the session does when a reply violates its schema."""

    def run(self, request, artifact_dir=None):
        raise InvalidAgentResponseError("agent reply violated its schema")


def _write_skill_study(tmp_path):
    """Write a one-node skill graph recipe and return its directory."""
    # Config discovery infers the TEMPLATE defaults from the egs3/<corpus>/<system>
    # layout.
    recipe_dir = tmp_path / "egs3" / "integration" / "esp2_asr"
    recipe_dir.mkdir(parents=True)
    skill_file = recipe_dir / ".agents/skills/dummy_analysis/SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("Use the provided study context.", encoding="utf-8")
    (recipe_dir / "conf").mkdir()
    (recipe_dir / "conf" / "atlas.yaml").write_text(
        "atlas:\n"
        f"  study_name: {STUDY}\n"
        f"  study_dir: exp/atlas/{STUDY}\n"
        "  application: graph.yaml\n"
        "  objective_file: program.md\n"
        "  metric: {name: score, mode: min}\n"
        "  budget: {max_trials: 1, max_failures: 1}\n"
        "  tick_interval_sec_idle: 1\n"
        "  submission: {resources: {}}\n"
        "  agent: {provider: codex}\n",
        encoding="utf-8",
    )
    (recipe_dir / "graph.yaml").write_text(
        "name: dummy-integration\nversion: 1\nstart: analyze\nnodes:\n"
        "  analyze:\n"
        "    target: espnet3.bin.atlas.stages.skill.SkillStage\n"
        "    execution: local\n"
        "    skill: dummy_analysis\n"
        "    output_file: reports/analysis.md\n"
        "    output_key: report\n"
        "    output_schema:\n"
        "      report: {type: string}\n"
        "      summary: {type: string}\n"
        "    terminal: true\n",
        encoding="utf-8",
    )
    return recipe_dir


def _init_study(tmp_path, monkeypatch, agent):
    """Init a skill-graph study driven by ``agent``; return ``(recipe, study)``."""
    recipe_dir = _write_skill_study(tmp_path)

    def build_agent(config, recipe):
        return agent

    monkeypatch.setattr(command, "_build_agent", build_agent)
    config = recipe_dir / "conf" / "atlas.yaml"
    main(["atlas", "init", "--recipe-dir", str(recipe_dir), "--config", str(config)])
    return recipe_dir, recipe_dir / "exp" / "atlas" / STUDY


def test_cli_runs_skill_graph_to_completion_with_dummy_agent(tmp_path, monkeypatch):
    """Run init and run commands through a skill graph without external agents."""
    agent = DummyCodingAgent()
    recipe_dir, study_dir = _init_study(tmp_path, monkeypatch, agent)
    main(
        [
            "atlas",
            "run",
            "--study-dir",
            str(study_dir),
            "--recipe-dir",
            str(recipe_dir),
            "--poll-interval",
            "0.01",
        ]
    )

    state = StateStore(study_dir)
    (node_run,) = state.list_node_runs(STUDY)
    request, artifact_dir = agent.requests[0]
    assert len(agent.requests) == 1
    assert request.task == "dummy_analysis"
    assert (
        request.context_files["skill_instructions"] == "Use the provided study context."
    )
    assert artifact_dir == study_dir / "node_runs" / node_run["run_id"]
    assert (study_dir / "reports/analysis.md").read_text() == "# Dummy report\n"
    assert state.get_study(STUDY).status == "completed"
    assert (node_run["status"], node_run["result_status"]) == ("completed", "terminal")
    assert state.get_agent_session_id(STUDY) == "dummy-session"
    assert state.is_agent_context_initialized(STUDY) is True
    with (study_dir / "state_events.csv").open(newline="", encoding="utf-8") as handle:
        events = list(csv.DictReader(handle))
    assert [json.loads(event["event_type"]) for event in events] == [
        "node_started",
        "node_finished",
        "study_completed",
    ]
    assert json.loads(json.loads(events[-1]["payload_json"]))["status"] == "terminal"


def test_invalid_agent_response_is_recorded_as_a_failed_node_run(tmp_path, monkeypatch):
    recipe_dir, study_dir = _init_study(tmp_path, monkeypatch, InvalidReplyAgent())
    # One tick, not `atlas run`: a failed node run schedules nothing further, so
    # the run loop would wait for work that never comes.
    command._load_runtime(study_dir, recipe_dir).tick()

    (node_run,) = StateStore(study_dir).list_node_runs(STUDY)
    assert node_run["result_status"] == "failure"
    result = json.loads(node_run["result_payload_json"])
    assert result["payload"]["invalid_agent_response"] is True
    assert "violated its schema" in result["message"]
    failure_file = study_dir / "node_runs" / node_run["run_id"] / ".stage_failure.json"
    assert json.loads(failure_file.read_text(encoding="utf-8"))["status"] == "failure"
