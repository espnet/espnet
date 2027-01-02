"""Tests for the propose_trial skill stage and its config resolution."""

from __future__ import annotations

import pytest

from espnet3.bin.atlas.core.models import Trial
from espnet3.bin.atlas.stages import trial_configs, trial_files
from espnet3.bin.atlas.stages.propose_trial import ProposeTrialStage
from test.espnet3.bin.atlas._helpers import (
    PROPOSE_SKILL,
    STUDY,
    _failure,
    _FakeAgent,
    _FakeScheduler,
    _proposal,
    load_yaml,
)


def test_propose_trial_writes_resolved_configs_for_a_schema_reply(env):
    """Turn a schema-shaped reply into a proposed trial with configs on disk."""
    result, context, agent = env.propose()

    assert result.status == "success"
    assert result.payload == {"trial_id": "trial_000001"}
    trial_dir = env.study_dir / "trials" / "trial_000001"
    training = load_yaml(trial_dir / "resolved_training_config.yaml")
    assert training["optimizer"]["lr"] == 0.001
    assert training["model"]["vocab_size"] == 100
    assert training["exp_tag"] == "trial_000001"
    assert training["exp_dir"] == str(trial_dir / "exp")
    inference = load_yaml(trial_dir / "resolved_inference_config.yaml")
    assert inference["inference_dir"] == str(trial_dir / "inference")
    assert load_yaml(trial_dir / "resolved_metrics_config.yaml")["metric"] == "wer"
    assert load_yaml(trial_dir / "config_patch.yaml") == {"optimizer.lr": 0.001}
    assert (trial_dir / "rationale.md").read_text() == "try it"
    meta = load_yaml(trial_dir / "trial.yaml")
    assert (meta["status"], meta["rationale"], meta["removed_keys"]) == (
        "proposing",
        "try it",
        [],
    )
    stored = env.state.get_trial("trial_000001")
    assert (stored.status, stored.codex_thread_id) == ("proposed", "thread-1")
    assert stored.config_patch["optimizer.lr"] == 0.001
    assert stored.resolved_config_path == trial_dir / "resolved_training_config.yaml"
    assert stored.expected_effect == "better" and stored.risk == "low"
    assert result.artifacts["training_config"].endswith("resolved_training_config.yaml")
    request, artifact_dir = agent.requests[0]
    assert request.task == PROPOSE_SKILL
    assert request.objective == "Minimize WER."
    assert artifact_dir == trial_dir / PROPOSE_SKILL
    assert request.allowed_actions == ["read_only"]
    assert "lr: 0.01" in request.repo_context
    assert request.output_schema["properties"]["status"]["enum"] == [
        "success",
        "duplicate",
        "no_budget",
        "failure",
    ]
    assert "config_patches" in request.output_schema["required"]


def test_propose_trial_returns_no_budget_when_scheduler_stops(env):
    """Short-circuit without calling the agent when the budget is spent."""
    agent = _FakeAgent()
    context = env.make(agent=agent, scheduler=_FakeScheduler(stop=True))

    result = ProposeTrialStage().run(context)

    assert result.status == "no_budget"
    assert agent.requests == []
    assert env.state.list_trials(STUDY) == []


def test_propose_trial_cancels_the_trial_when_the_agent_fails(env):
    """Report failure and cancel the provisional trial on an agent error."""
    result = ProposeTrialStage().run(env.make(agent=_FakeAgent(_failure())))

    assert result.status == "failure"
    assert "Proposal agent failed: boom" in result.message
    assert env.state.get_trial("trial_000001").status == "cancelled"


def test_propose_trial_drops_keys_outside_the_search_space(env):
    """Keep allowed keys and record removed ones in trial metadata."""
    atlas = {"search_space": {"allowed_keys": ["optimizer.*"]}}
    result, _, _ = env.propose(
        {"optimizer.lr": 0.1, "trainer.max_epochs": 99}, atlas=atlas
    )

    assert result.status == "success"
    trial_dir = env.study_dir / "trials" / "trial_000001"
    assert load_yaml(trial_dir / "trial.yaml")["removed_keys"] == ["trainer.max_epochs"]
    assert (
        load_yaml(trial_dir / "resolved_training_config.yaml")["trainer"]["max_epochs"]
        == 2
    )


def test_propose_trial_fails_when_the_patch_is_emptied_by_validation(env):
    """Fail the proposal if every patched key is denied."""
    atlas = {"search_space": {"denied_keys": ["optimizer.*"]}}
    result, _, _ = env.propose({"optimizer.lr": 0.1}, atlas=atlas)

    assert result.status == "failure"
    assert "Patch became empty" in result.message
    assert env.state.get_trial("trial_000001").status == "cancelled"


@pytest.mark.parametrize(
    "second_patch,kind",
    [
        ({"optimizer.lr": 0.001}, "patch"),
        ({"optimizer.lr": 0.001, "optimizer.eps": 1.0e-8}, "effective training config"),
    ],
)
def test_propose_trial_rejects_duplicates_by_patch_or_resolved_config(
    env, second_patch, kind
):
    """Cancel a proposal repeating an earlier patch or resolving to the same config."""
    assert env.propose({"optimizer.lr": 0.001})[0].status == "success"

    second, _, _ = env.propose(second_patch)

    assert second.status == "duplicate"
    assert f"Duplicate {kind}: same as trial_000001" in second.message
    assert env.state.get_trial("trial_000002").status == "cancelled"
    assert second.payload.get("duplicate_of") == (
        None if kind == "patch" else "trial_000001"
    )


def test_propose_trial_keeps_only_known_extra_stages(env):
    """Unknown and graph-only extra stages are dropped from the trial."""
    agent = _FakeAgent(
        _proposal(
            {"optimizer.lr": 0.5},
            extra_stages=["bogus", "implement_code", "train_tokenizer"],
        )
    )

    result = ProposeTrialStage().run(env.make(agent=agent))

    assert (result.status, result.next_node) == ("success", None)
    assert env.state.get_trial("trial_000001").extra_stages == ["train_tokenizer"]


def test_propose_trial_reuses_a_provisional_trial(env):
    """Continue the same trial id when a proposing trial has no config yet."""
    trial = Trial(trial_id="trial_000001", study_id=STUDY, status="proposing")
    env.state.create_trial(trial)
    context = env.make(agent=_FakeAgent(_proposal({"optimizer.lr": 0.2})), trial=trial)

    result = ProposeTrialStage().run(context)

    assert (result.status, result.payload["trial_id"]) == ("success", "trial_000001")
    assert len(env.state.list_trials(STUDY)) == 1


def test_propose_trial_links_parent_and_inflight_patches(env):
    """Pass in-flight patches to the agent and parent the next trial."""
    env.propose({"optimizer.lr": 0.001})
    (env.recipe / "src-checklist.md").write_text("- check things")
    (env.study_dir / "knowledge" / "knowledge_pack.md").write_text("KNOW")

    _, _, agent = env.propose({"optimizer.lr": 0.002})

    request = agent.requests[0][0]
    assert request.inflight_patches == [{"optimizer.lr": 0.001}]
    assert "KNOW" in request.knowledge and "- check things" in request.knowledge
    assert request.context_files["checklist"].endswith("src-checklist.md")
    assert "trial_000001" in request.trial_history_csv
    assert env.state.get_trial("trial_000002").parent_trial_id == "trial_000001"


def test_propose_trial_marks_unreadable_base_configs_unavailable(env):
    """Show ``(unavailable)`` to the agent when a base config cannot load."""
    (env.recipe / "conf" / "metrics.yaml").unlink()
    agent = _FakeAgent(_proposal({"optimizer.lr": 0.3}))

    with pytest.raises(FileNotFoundError):
        ProposeTrialStage().run(env.make(agent=agent))

    assert "(unavailable)" in agent.requests[0][0].repo_context


def test_config_signature_ignores_trial_paths_and_logger_names(tmp_path):
    """Normalize generated paths and logger names before comparing configs."""
    a = {"exp_dir": "x", "p": f"{tmp_path}/a", "trainer": {"logger": {"n": 1}}}
    b = {"exp_dir": "y", "p": f"{tmp_path}/a", "trainer": {"logger": {"n": 2}}}
    assert trial_configs.config_signature(
        a, tmp_path
    ) == trial_configs.config_signature(b, tmp_path)
    assert trial_configs._normalize([f"{tmp_path}/z", 3], tmp_path) == [
        "<trial_dir>/z",
        3,
    ]


def test_cancelled_reservation_does_not_make_empty_proposal_duplicate(env):
    """A failed agent call without a config is not an existing experiment."""
    assert (
        ProposeTrialStage().run(env.make(agent=_FakeAgent(_failure()))).status
        == "failure"
    )
    assert (
        ProposeTrialStage().run(env.make(agent=_FakeAgent(_proposal({})))).status
        == "success"
    )


def test_failed_metadata_write_does_not_publish_proposed_trial(env, monkeypatch):
    """A partial trial remains provisional if its metadata cannot be written."""
    save = trial_files.save_yaml

    def fail_metadata(path, *args, **kwargs):
        if path.name == "trial.yaml" and (path.parent / "rationale.md").exists():
            raise OSError("metadata write failed")
        return save(path, *args, **kwargs)

    monkeypatch.setattr(trial_files, "save_yaml", fail_metadata)
    with pytest.raises(OSError, match="metadata write failed"):
        env.propose()
    assert env.state.get_trial("trial_000001").status == "proposing"
