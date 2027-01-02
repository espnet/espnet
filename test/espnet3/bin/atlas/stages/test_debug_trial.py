"""Tests for the debug_trial skill stage and how it applies a fix."""

from __future__ import annotations

from espnet3.bin.atlas.stages.debug_trial import DebugTrialStage
from test.espnet3.bin.atlas._helpers import (
    DEBUG_SKILL,
    _debug_reply,
    _failure,
    _FakeAgent,
    load_yaml,
)


def _debug_context(env, agent, failed_stage="train", **kwargs):
    """Propose a trial, record its failed run, and return a debug context."""
    env.propose({"optimizer.lr": 0.001})
    trial = env.state.get_trial("trial_000001")
    trial.status, trial.attempt_count = "failed", 1
    env.state.update_trial(trial)
    if failed_stage:
        env.record_run_trial(trial.trial_id, failed_stage)
    return env.make(agent=agent, trial=trial, node_name="debug_trial", **kwargs)


def test_debug_trial_retries_unchanged_when_the_agent_fails(env):
    """Retry the same trial without a fix if the debug agent errors."""
    result = DebugTrialStage().run(_debug_context(env, _FakeAgent(_failure())))

    assert (result.status, result.next_node) == ("continue", "run_trial")


def test_debug_trial_reflects_when_the_agent_fails_at_the_attempt_limit(env):
    """Route to reflect when the agent fails and no attempts remain."""
    context = _debug_context(env, _FakeAgent(_failure()))
    context.current_trial.attempt_count = 3

    result = DebugTrialStage().run(context)

    assert result.next_node == "reflect"
    assert "attempt limit" in result.message


def test_debug_trial_reflects_after_a_successful_reply_at_the_attempt_limit(env):
    """Record the debug note and reflect when attempts are exhausted."""
    context = _debug_context(
        env, _FakeAgent(_debug_reply(training={"optimizer.lr": 0.0001}))
    )
    context.current_trial.attempt_count = 3

    result = DebugTrialStage().run(context)

    assert result.next_node == "reflect"
    assert "root_cause: bad lr" in env.state.get_trial("trial_000001").reflection


def test_debug_trial_honors_explicit_should_retry_false(env):
    """Route to reflect when the agent explicitly declines retry."""
    result = DebugTrialStage().run(
        _debug_context(env, _FakeAgent(_debug_reply(should_retry=False)))
    )

    assert (result.status, result.next_node) == ("continue", "reflect")
    trial_dir = env.study_dir / "trials" / "trial_000001"
    assert "should_retry: False" in (trial_dir / "debug.md").read_text()
    assert "bad lr" in env.state.get_trial("trial_000001").reflection


def test_debug_trial_retries_unchanged_when_retry_requested_without_patch(env):
    """Retry unchanged when should_retry=True but no patch/files were returned."""
    result = DebugTrialStage().run(
        _debug_context(env, _FakeAgent(_debug_reply(should_retry=True)))
    )

    assert (result.status, result.next_node) == ("success", "run_trial")
    assert "no fix" in result.message


def test_debug_trial_applies_a_training_patch_and_restarts_training(env):
    """Re-resolve configs, merge the patch, and drop the stale checkpoint."""
    trial_dir = env.study_dir / "trials" / "trial_000001"
    reply = _debug_reply(
        training={"optimizer.lr": 0.0005, "dataset.preprocessor.speed": 3}
    )
    context = _debug_context(env, _FakeAgent(reply))
    ckpt = trial_dir / "exp" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("stale")

    result = DebugTrialStage().run(context)

    assert (result.status, result.next_node) == ("success", "run_trial")
    training = load_yaml(trial_dir / "resolved_training_config.yaml")
    assert training["optimizer"]["lr"] == 0.0005
    assert training["dataset"]["preprocessor"]["speed"] == 3
    patch = env.state.get_trial("trial_000001").config_patch
    assert patch == {"optimizer.lr": 0.0005, "dataset.preprocessor.speed": 3}
    assert load_yaml(trial_dir / "config_patch.yaml") == patch
    assert (trial_dir / "resolved_metrics_config.yaml").is_file()
    assert not ckpt.exists()


def test_debug_trial_applies_an_inference_patch_after_an_eval_failure(env):
    """Patch inference config, drop path-redirecting keys, keep the patch file."""
    trial_dir = env.study_dir / "trials" / "trial_000001"
    reply = _debug_reply(inference={"beam": 8, "inference_dir": "/evil", "": 1})
    context = _debug_context(env, _FakeAgent(reply), failed_stage="eval")
    (trial_dir / "inference_config_patch.yaml").write_text("old: 1\n")
    ckpt = trial_dir / "exp" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("keep")

    result = DebugTrialStage().run(context)

    assert result.next_node == "run_trial"
    inference = load_yaml(trial_dir / "resolved_inference_config.yaml")
    assert inference["beam"] == 8
    assert inference["inference_dir"] == str(trial_dir / "inference")
    assert load_yaml(trial_dir / "inference_config_patch.yaml") == {"old": 1, "beam": 8}
    assert (
        "removed_inference_keys: ['inference_dir', '']"
        in (trial_dir / "debug.md").read_text()
    )
    assert ckpt.exists()  # training resumes; only evaluation re-runs


def test_debug_trial_ignores_an_inference_patch_after_a_training_failure(env):
    """Only an inference/measure failure justifies touching evaluation."""
    reply = _debug_reply(
        training=[("tokenizer.vocab_size", 6000), ("stats_dir", "/evil/stats")],
        inference={"beam": 8},
    )
    context = _debug_context(env, _FakeAgent(reply), failed_stage="train")

    result = DebugTrialStage().run(context)

    assert (result.status, result.next_node) == ("success", "run_trial")
    updated = env.state.get_trial("trial_000001")
    assert "stats_dir" not in updated.config_patch
    assert updated.config_patch["tokenizer.vocab_size"] == 6000
    trial_dir = env.study_dir / "trials" / "trial_000001"
    assert not (trial_dir / "inference_config_patch.yaml").exists()
    assert "removed_inference_keys: ['beam']" in (trial_dir / "debug.md").read_text()


def test_debug_trial_hands_a_code_fix_back_to_the_graph(env):
    """A source edit restarts training and lets the graph route the retry."""
    context = _debug_context(
        env, _FakeAgent(_debug_reply(files_modified=["src/model.py"]))
    )
    ckpt = env.study_dir / "trials" / "trial_000001" / "exp" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("stale")

    result = DebugTrialStage().run(context)

    assert (result.status, result.next_node) == ("success", None)
    assert not ckpt.exists()


def test_debug_trial_request_shows_logs_configs_and_the_failed_stage(env):
    """Expose the latest attempt's logs and what failed; actions come from the graph."""
    agent = _FakeAgent(_failure())
    context = _debug_context(env, agent, failed_stage="eval")
    context.current_trial.attempt_count = 2
    (env.study_dir / "trials.csv").write_text("h\n")
    (env.study_dir / "knowledge" / "knowledge_pack.md").write_text("KP")

    DebugTrialStage().run(context)

    request, _ = agent.requests[0]
    assert request.task == DEBUG_SKILL
    assert request.context_files["attempt_stdout"].endswith(
        "attempts/attempt_000002/stdout.log"
    )
    assert request.allowed_actions == ["file_write", "pixi_add"]
    assert request.knowledge == "KP"
    assert request.trial_history_csv == "h\n"
    assert "failed command group: eval" in request.repo_context
    assert "lr: 0.01" in request.repo_context


def test_debug_trial_filters_training_patch_by_search_space(env):
    """Drop denied training keys; a fully denied patch means no fix."""
    atlas = {"search_space": {"denied_keys": ["optimizer.*"]}}
    context = _debug_context(
        env, _FakeAgent(_debug_reply(training={"optimizer.lr": 9.0})), atlas=atlas
    )

    result = DebugTrialStage().run(context)

    assert result.next_node == "run_trial"
    assert "Debug found no fix" in result.message
    assert env.state.get_trial("trial_000001").config_patch["optimizer.lr"] == 0.001
