"""Tests for espnet3.bin.atlas.stages.debug_trial."""

from __future__ import annotations

from espnet3.bin.atlas.stages.debug_trial import DebugTrialStage
from espnet3.bin.atlas.stages.stage_status import _read_stage_status, _set_stage_status
from test.espnet3.bin.atlas._helpers import (  # noqa: F401
    INFERENCE_YAML,
    METRICS_YAML,
    TRAINING_YAML,
    _debug_reply,
    _failure,
    _FakeAgent,
    _FakeScheduler,
    _proposal,
    load_yaml,
)


def _propose(env, patch=None, **kwargs):
    return env.propose(patch, **kwargs)


_load_yaml = load_yaml


# ----------------------------------------------------------------- debug_trial


def _proposed_context(env, agent, **kwargs):
    """Propose a trial and return a context positioned on it for debugging."""
    _propose(env, {"optimizer.lr": 0.001})
    trial = env.state.get_trial("trial_000001")
    return env.make(agent=agent, trial=trial, **kwargs)


def test_debug_trial_retries_unchanged_when_the_agent_fails(env):
    """Retry the same trial without a fix if the debug agent errors."""
    context = _proposed_context(env, _FakeAgent(_failure()))

    result = DebugTrialStage().run(context)

    assert result.status == "continue"
    assert result.next_node == "run_trial"


def test_debug_trial_reflects_when_the_agent_fails_at_the_attempt_limit(env):
    """Route to reflect when the agent fails and no attempts remain."""
    context = _proposed_context(env, _FakeAgent(_failure()))
    context.current_trial.attempt_count = 3

    result = DebugTrialStage().run(context)

    assert result.next_node == "reflect"
    assert "attempt limit" in result.message


def test_debug_trial_reflects_after_a_successful_reply_at_the_attempt_limit(env):
    """Record the debug note and reflect when attempts are exhausted."""
    context = _proposed_context(
        env, _FakeAgent(_debug_reply(training={"optimizer.lr": 0.0001}))
    )
    context.current_trial.attempt_count = 3

    result = DebugTrialStage().run(context)

    assert result.next_node == "reflect"
    assert "root_cause: bad lr" in env.state.get_trial("trial_000001").reflection


def test_debug_trial_honors_explicit_should_retry_false(env):
    """Route to reflect when the agent explicitly declines retry."""
    context = _proposed_context(env, _FakeAgent(_debug_reply(should_retry=False)))

    result = DebugTrialStage().run(context)

    assert result.status == "continue"
    assert result.next_node == "reflect"
    trial_dir = env.study_dir / "trials" / "trial_000001"
    assert "should_retry: False" in (trial_dir / "debug.md").read_text()
    assert "bad lr" in env.state.get_trial("trial_000001").reflection


def test_debug_trial_retries_unchanged_when_retry_requested_without_patch(env):
    """Retry unchanged when should_retry=True but no patch/files were returned."""
    context = _proposed_context(env, _FakeAgent(_debug_reply(should_retry=True)))

    result = DebugTrialStage().run(context)

    assert result.status == "success"
    assert result.next_node == "run_trial"


def test_debug_trial_applies_a_training_patch_and_invalidates_stages(env):
    """Re-resolve configs, merge the patch and mark affected stages pending."""
    trial_dir = env.study_dir / "trials" / "trial_000001"
    reply = _debug_reply(
        training={"optimizer.lr": 0.0005, "dataset.preprocessor.speed": 3}
    )
    context = _proposed_context(env, _FakeAgent(reply))
    for stage in ("collect_stats", "train", "infer", "measure"):
        _set_stage_status(trial_dir, stage, "completed", "a1")

    result = DebugTrialStage().run(context)

    assert result.status == "success"
    assert result.next_node == "run_trial"
    training = _load_yaml(trial_dir / "resolved_training_config.yaml")
    assert training["optimizer"]["lr"] == 0.0005
    assert training["dataset"]["preprocessor"]["speed"] == 3
    patch = env.state.get_trial("trial_000001").config_patch
    assert patch == {"optimizer.lr": 0.0005, "dataset.preprocessor.speed": 3}
    assert (trial_dir / "resolved_metrics_config.yaml").is_file()
    stages = _read_stage_status(trial_dir)["stages"]
    assert all(
        stages[s]["status"] == "pending"
        for s in ("collect_stats", "train", "infer", "measure")
    )
    assert stages["train"]["history"][-1]["reason"] == "debug config patch applied"


def test_debug_trial_applies_an_inference_patch_and_strips_runtime_keys(env):
    """Patch inference config, drop path-redirecting keys, keep the patch file."""
    trial_dir = env.study_dir / "trials" / "trial_000001"
    reply = _debug_reply(inference={"beam": 8, "inference_dir": "/evil", "": 1})
    context = _proposed_context(env, _FakeAgent(reply))
    for stage, status in (
        ("train", "completed"),
        ("infer", "failed"),
        ("measure", "pending"),
    ):
        _set_stage_status(trial_dir, stage, status, "a1")
    (trial_dir / "inference_config_patch.yaml").write_text("old: 1\n")

    result = DebugTrialStage().run(context)

    assert result.next_node == "run_trial"
    inference = _load_yaml(trial_dir / "resolved_inference_config.yaml")
    assert inference["beam"] == 8
    assert inference["inference_dir"] == str(trial_dir / "inference")
    assert _load_yaml(trial_dir / "inference_config_patch.yaml") == {
        "old": 1,
        "beam": 8,
    }
    stages = _read_stage_status(trial_dir)["stages"]
    assert stages["train"]["status"] == "completed"
    assert stages["infer"]["status"] == "pending"
    assert stages["measure"]["status"] == "pending"
    assert (
        "removed_inference_keys: ['inference_dir', '']"
        in (trial_dir / "debug.md").read_text()
    )


def test_debug_trial_invalidates_every_stage_after_a_code_fix(env):
    """Treat a source edit as invalidating all recorded stages."""
    trial_dir = env.study_dir / "trials" / "trial_000001"
    reply = _debug_reply(files_modified=["src/model.py"])
    context = _proposed_context(env, _FakeAgent(reply))
    for stage in ("train", "infer"):
        _set_stage_status(trial_dir, stage, "completed", "a1")

    result = DebugTrialStage().run(context)

    assert result.status == "success"
    assert result.next_node is None
    stages = _read_stage_status(trial_dir)["stages"]
    assert {s["status"] for s in stages.values()} == {"pending"}


def test_debug_trial_request_includes_attempt_logs_and_respects_code_edit(env):
    """Expose the latest attempt's logs and honour ``allow_pixi=False``."""
    agent = _FakeAgent(_failure())
    context = _proposed_context(
        env,
        agent,
        atlas={"code_edit": {"allowed_dirs": ["src"], "allow_pixi": False}},
    )
    context.current_trial.attempt_count = 2
    (env.study_dir / "trials.csv").write_text("h\n")
    (env.study_dir / "knowledge" / "knowledge_pack.md").write_text("KP")
    trial_dir = env.study_dir / "trials" / "trial_000001"
    (trial_dir / "inference_config_patch.yaml").write_text("")

    DebugTrialStage().run(context)

    request, _ = agent.requests[0]
    assert request.task == "debug"
    assert request.context_files["attempt_stdout"].endswith(
        "attempts/attempt_000002/stdout.log"
    )
    assert request.allowed_actions == ["file_write"]
    assert request.knowledge == "KP"
    assert request.trial_history_csv == "h\n"


def test_debug_trial_filters_training_patch_by_search_space(env):
    """Drop denied training keys; a fully denied patch means no fix."""
    atlas = {"search_space": {"denied_keys": ["optimizer.*"]}}
    context = _proposed_context(
        env,
        _FakeAgent(_debug_reply(training={"optimizer.lr": 9.0})),
        atlas=atlas,
    )

    result = DebugTrialStage().run(context)

    assert result.next_node == "run_trial"
    assert "Debug found no fix" in result.message
    assert env.state.get_trial("trial_000001").config_patch["optimizer.lr"] == 0.001


def test_debug_trial_filters_runtime_keys_guards_infer_patch_and_invalidates(tmp_path):
    """Runtime keys are stripped, inference patches need an inference failure."""
    from omegaconf import OmegaConf

    from espnet3.bin.atlas.core.models import StageContext
    from espnet3.bin.atlas.core.state import StateStore
    from espnet3.bin.atlas.stages.stage_status import (
        _read_stage_status,
        _set_stage_status,
    )
    from test.espnet3.bin.atlas._helpers import _StaticAgent, _trial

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
    state.create_or_load_study("study", study_dir)
    trial = _trial(
        "trial_000001",
        status="failed",
        config_patch={"optimizer.lr": 0.001},
        attempt_count=1,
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
                "study_name": "study",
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
        graph=None,
        config=config,
        state=state,
        agent=agent,
        logger=None,
        scheduler=None,
        current_trial=trial,
    )
    result = DebugTrialStage().run(context)
    assert (result.status, result.next_node) == ("success", "run_trial")
    updated = state.get_trial(trial.trial_id)
    assert "stats_dir" not in updated.config_patch
    assert updated.config_patch["tokenizer.vocab_size"] == 6000
    assert not (trial_dir / "inference_config_patch.yaml").exists()
    stages = _read_stage_status(trial_dir)["stages"]
    assert (
        stages["train_tokenizer"]["status"]
        == stages["collect_stats"]["status"]
        == "pending"
    )
    assert not stale_ckpt.exists()
