"""Tests for the propose and debug skill stages and their config handling."""

from __future__ import annotations

import pytest

from espnet3.bin.atlas.core import study_files
from espnet3.bin.atlas.core.models import Trial
from espnet3.bin.atlas.stages import trial_configs
from espnet3.bin.atlas.stages.debug_trial import DebugTrialStage
from espnet3.bin.atlas.stages.propose_trial import ProposeTrialStage
from test.espnet3.bin.atlas._helpers import (
    DEBUG_SKILL,
    PROPOSE_SKILL,
    STUDY,
    FakeScheduler,
    QueuedAgent,
    debug_reply,
    failure,
    load_yaml,
    proposal,
)

# ---------------------------------------------------------------------- propose


def test_propose_trial_writes_resolved_configs_for_a_schema_reply(env):
    """Turn a schema-shaped reply into a proposed trial with configs on disk."""
    result, context, agent = env.propose()

    assert result.status == "success"
    assert result.payload == {"trial_id": "trial_000001"}
    trial_dir = env.trial_dir()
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
    assert request.context_files["program"] == str(env.study_dir / "program.md")
    assert request.context_files["training_config"].endswith("training.yaml")
    assert artifact_dir == trial_dir / PROPOSE_SKILL
    assert request.allowed_actions == ["read_only"]
    assert request.output_schema["properties"]["status"]["enum"] == [
        "success",
        "duplicate",
        "no_budget",
    ]
    assert "config_patches" in request.output_schema["required"]


def test_propose_trial_returns_no_budget_when_scheduler_stops(env):
    agent = QueuedAgent()
    context = env.make(agent=agent, scheduler=FakeScheduler(stop=True))
    result = ProposeTrialStage().run(context)
    assert result.status == "no_budget"
    assert agent.requests == [] and env.state.list_trials(STUDY) == []


def test_propose_trial_cancels_the_trial_and_stops_the_study_when_the_agent_fails(env):
    """A failed reservation is cancelled; the study stops instead of completing."""
    scheduler = FakeScheduler()
    context = env.make(agent=QueuedAgent(failure()), scheduler=scheduler)
    result = ProposeTrialStage().run(context)
    assert result.status == "failure"
    assert "Proposal agent failed after retries: boom" in result.message
    assert result.payload["invalid_agent_response"] is True
    assert env.state.get_trial("trial_000001").status == "cancelled"
    ((reason, details),) = scheduler.stops
    assert "boom" in reason and details == {"task": "propose"}
    assert env.state.get_study(STUDY).status == "stopped"
    env.state.update_study_status(STUDY, "running")
    # The cancelled reservation has no config, so an empty proposal is not a duplicate.
    retry = ProposeTrialStage().run(env.make(agent=QueuedAgent(proposal({}))))
    assert retry.status == "success"


@pytest.mark.parametrize(
    "search_space, patch, status, removed",
    [
        (
            {"allowed_keys": ["optimizer.*"]},
            {"optimizer.lr": 0.1, "trainer.max_epochs": 99},
            "success",
            ["trainer.max_epochs"],
        ),
        ({"denied_keys": ["optimizer.*"]}, {"optimizer.lr": 0.1}, "failure", None),
    ],
)
def test_propose_trial_applies_the_search_space(
    env, search_space, patch, status, removed
):
    """Keys outside the search space are dropped; an emptied patch fails."""
    result, _, _ = env.propose(patch, atlas={"search_space": search_space})
    assert result.status == status
    if status == "success":
        assert load_yaml(env.trial_dir() / "trial.yaml")["removed_keys"] == removed
        training = load_yaml(env.trial_dir() / "resolved_training_config.yaml")
        assert training["trainer"]["max_epochs"] == 2
    else:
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
    assert env.propose({"optimizer.lr": 0.001})[0].status == "success"
    second, _, _ = env.propose(second_patch)
    assert second.status == "duplicate"
    assert f"Duplicate {kind}: same as trial_000001" in second.message
    assert env.state.get_trial("trial_000002").status == "cancelled"
    expected_duplicate = None if kind == "patch" else "trial_000001"
    assert second.payload.get("duplicate_of") == expected_duplicate


def test_propose_trial_keeps_only_known_extra_stages(env):
    extra_stages = ["bogus", "implement_code", "train_tokenizer"]
    agent = QueuedAgent(proposal({"optimizer.lr": 0.5}, extra_stages=extra_stages))
    result = ProposeTrialStage().run(env.make(agent=agent))
    assert (result.status, result.next_node) == ("success", None)
    assert env.state.get_trial("trial_000001").extra_stages == ["train_tokenizer"]


def test_propose_trial_reuses_a_provisional_trial(env):
    """Continue the same trial id when a proposing trial has no config yet."""
    trial = Trial(trial_id="trial_000001", study_id=STUDY, status="proposing")
    env.state.create_trial(trial)
    agent = QueuedAgent(proposal({"optimizer.lr": 0.2}))
    result = ProposeTrialStage().run(env.make(agent=agent, trial=trial))
    assert (result.status, result.payload["trial_id"]) == ("success", "trial_000001")
    assert len(env.state.list_trials(STUDY)) == 1


def test_propose_trial_links_parent_and_inflight_patches(env):
    """Pass in-flight patches and the checklist to the agent; parent the next trial."""
    env.propose({"optimizer.lr": 0.001})
    (env.recipe / "src-checklist.md").write_text("- check things")

    _, _, agent = env.propose({"optimizer.lr": 0.002})

    request = agent.requests[0][0]
    assert request.inflight_patches == [{"optimizer.lr": 0.001}]
    assert request.context_files["checklist"].endswith("src-checklist.md")
    assert request.context_files["knowledge_pack"].endswith("knowledge_pack.md")
    assert request.context_files["trial_history"] == str(env.study_dir / "trials.csv")
    assert env.state.get_trial("trial_000002").parent_trial_id == "trial_000001"


def test_propose_trial_fails_when_a_base_config_is_missing(env):
    (env.recipe / "conf" / "metrics.yaml").unlink()
    agent = QueuedAgent(proposal({"optimizer.lr": 0.3}))
    with pytest.raises(FileNotFoundError):
        ProposeTrialStage().run(env.make(agent=agent))
    assert agent.requests[0][0].context_files["metrics_config"].endswith("metrics.yaml")


def test_config_signature_ignores_trial_paths_and_logger_names(tmp_path):
    first = {"exp_dir": "x", "p": f"{tmp_path}/a", "trainer": {"logger": {"n": 1}}}
    second = {"exp_dir": "y", "p": f"{tmp_path}/a", "trainer": {"logger": {"n": 2}}}
    assert trial_configs.config_signature(
        first, tmp_path
    ) == trial_configs.config_signature(second, tmp_path)
    normalized = trial_configs._normalize([f"{tmp_path}/z", 3], tmp_path)
    assert normalized == ["<trial_dir>/z", 3]


def test_failed_metadata_write_does_not_publish_proposed_trial(env, monkeypatch):
    """A partial trial remains provisional if its metadata cannot be written."""
    save = study_files.save_yaml

    def fail_metadata(path, *args, **kwargs):
        if path.name == "trial.yaml" and (path.parent / "rationale.md").exists():
            raise OSError("metadata write failed")
        return save(path, *args, **kwargs)

    monkeypatch.setattr(study_files, "save_yaml", fail_metadata)
    with pytest.raises(OSError, match="metadata write failed"):
        env.propose()
    assert env.state.get_trial("trial_000001").status == "proposing"


# ------------------------------------------------------------------------ debug


def _debug(env, response, trial=None, failed_stage="train", attempt_count=1, **kwargs):
    """Run debug on a failed trial (created unless given); return result, context."""
    if trial is None:
        trial = env.failed_trial(failed_stage, attempt_count)
    agent = QueuedAgent(response)
    context = env.make(agent=agent, trial=trial, node_name="debug_trial", **kwargs)
    return DebugTrialStage().run(context), context


@pytest.mark.parametrize(
    "response, attempt_count, status, next_node, fragment",
    [
        (failure(), 1, "continue", "run_trial", "without a fix"),
        (failure(), 3, "continue", "reflect", "attempt limit"),
        (debug_reply(training={"optimizer.lr": 0.0001}), 3, "continue", "reflect", ""),
        (debug_reply(should_retry=False), 1, "continue", "reflect", "declined"),
        (debug_reply(should_retry=True), 1, "success", "run_trial", "no fix"),
    ],
)
def test_debug_trial_routes_by_attempts_fix_and_retry_flag(
    env, response, attempt_count, status, next_node, fragment
):
    """Agent failure, the attempt limit, ``should_retry`` and an empty fix decide."""
    result, _ = _debug(env, response, attempt_count=attempt_count)
    assert (result.status, result.next_node) == (status, next_node)
    assert fragment in result.message
    if response.status == "success":
        assert "bad lr" in env.state.get_trial("trial_000001").reflection


def test_debug_trial_applies_a_training_patch_and_restarts_training(env):
    """Re-resolve configs, merge the patch, and drop the stale checkpoint."""
    trial_dir = env.trial_dir()
    reply = debug_reply(
        training={"optimizer.lr": 0.0005, "dataset.preprocessor.speed": 3}
    )
    checkpoint = trial_dir / "exp" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("stale")

    result, _ = _debug(env, reply)

    assert (result.status, result.next_node) == ("success", "run_trial")
    training = load_yaml(trial_dir / "resolved_training_config.yaml")
    assert training["optimizer"]["lr"] == 0.0005
    assert training["dataset"]["preprocessor"]["speed"] == 3
    patch = env.state.get_trial("trial_000001").config_patch
    assert patch == {"optimizer.lr": 0.0005, "dataset.preprocessor.speed": 3}
    assert load_yaml(trial_dir / "config_patch.yaml") == patch
    assert (trial_dir / "resolved_metrics_config.yaml").is_file()
    assert not checkpoint.exists()


def test_debug_trial_applies_an_inference_patch_only_after_an_eval_failure(env):
    """Patch inference after an eval failure; ignore it after a training failure."""
    trial = env.failed_trial("eval")
    trial_dir = env.trial_dir()
    reply = debug_reply(inference={"beam": 8, "inference_dir": "/evil", "": 1})
    (trial_dir / "inference_config_patch.yaml").write_text("old: 1\n")
    checkpoint = trial_dir / "exp" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("keep")

    result, _ = _debug(env, reply, trial=trial)

    assert result.next_node == "run_trial"
    inference = load_yaml(trial_dir / "resolved_inference_config.yaml")
    assert inference["beam"] == 8
    assert inference["inference_dir"] == str(trial_dir / "inference")
    assert load_yaml(trial_dir / "inference_config_patch.yaml") == {"old": 1, "beam": 8}
    note = (trial_dir / "debug.md").read_text()
    assert "removed_inference_keys: ['inference_dir', '']" in note
    assert checkpoint.exists()  # training resumes; only evaluation re-runs


def test_debug_trial_ignores_an_inference_patch_after_a_training_failure(env):
    reply = debug_reply(
        training=[("tokenizer.vocab_size", 6000), ("stats_dir", "/evil/stats")],
        inference={"beam": 8},
    )
    result, _ = _debug(env, reply, failed_stage="train")
    assert (result.status, result.next_node) == ("success", "run_trial")
    updated = env.state.get_trial("trial_000001")
    assert "stats_dir" not in updated.config_patch
    assert updated.config_patch["tokenizer.vocab_size"] == 6000
    assert not (env.trial_dir() / "inference_config_patch.yaml").exists()
    note = (env.trial_dir() / "debug.md").read_text()
    assert "removed_inference_keys: ['beam']" in note


def test_debug_trial_hands_a_code_fix_back_to_the_graph(env):
    """A source edit restarts training and lets the graph route the retry."""
    checkpoint = env.trial_dir() / "exp" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("stale")
    result, _ = _debug(env, debug_reply(files_modified=["src/model.py"]))
    assert (result.status, result.next_node) == ("success", None)
    assert not checkpoint.exists()


def test_debug_trial_request_shows_logs_configs_and_the_failed_stage(env):
    """Expose the latest attempt's logs and what failed; actions come from the graph."""
    trial = env.failed_trial("eval", attempt_count=2)
    _, context = _debug(env, failure(), trial=trial)
    request, _ = context.agent.requests[0]
    files = request.context_files
    assert request.task == DEBUG_SKILL
    assert files["attempt_stdout"].endswith("attempts/attempt_000002/stdout.log")
    assert request.allowed_actions == ["file_write", "pixi_add"]
    assert files["last_attempt"] == "failed command group: eval"
    assert files["resolved_training_config"].endswith("resolved_training_config.yaml")
    assert files["training_config"].endswith("training.yaml")
    assert files["knowledge_pack"] == str(
        env.study_dir / "knowledge" / "knowledge_pack.md"
    )


def test_debug_trial_filters_training_patch_by_search_space(env):
    """Drop denied training keys; a fully denied patch means no fix."""
    atlas = {"search_space": {"denied_keys": ["optimizer.*"]}}
    reply = debug_reply(training={"optimizer.lr": 9.0})
    result, _ = _debug(env, reply, atlas=atlas)
    assert result.next_node == "run_trial" and "no fix" in result.message
    assert env.state.get_trial("trial_000001").config_patch["optimizer.lr"] == 0.001
