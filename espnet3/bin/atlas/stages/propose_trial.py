"""Propose the next hyperparameter trial: the propose skill plus config resolution."""

from __future__ import annotations

from espnet3.bin.atlas.core.models import StageResult, Trial
from espnet3.bin.atlas.core.study_files import TrialDir
from espnet3.bin.atlas.stages.skill import SkillStage
from espnet3.bin.atlas.stages.trial_configs import (
    cancel,
    inflight_patches,
    propose_configs,
    recipe_config_paths,
)


def _is_reusable(trial) -> bool:
    """Whether a ``proposing`` trial without a config is reused for this proposal."""
    return bool(
        trial and trial.status == "proposing" and not trial.resolved_config_path
    )


class ProposeTrialStage(SkillStage):
    """Reserve a trial, ask the propose skill for a patch, then resolve its configs."""

    def prepare(self, context) -> StageResult | None:
        """Stop on an exhausted budget; otherwise reserve the provisional trial."""
        if context.scheduler.should_stop():
            return StageResult(status="no_budget", message="Budget exhausted")
        trial = context.current_trial
        if not _is_reusable(trial):
            trials = context.state.list_trials(context.scheduler.study_id)
            trial = Trial(
                trial_id=f"trial_{len(trials) + 1:06d}",
                study_id=str(context.scheduler.study_id),
                score_name=context.metric_name,
                parent_trial_id=trials[-1].trial_id if trials else None,
            )
            context.state.create_trial(trial)
            TrialDir(context.study_dir, trial.trial_id).write_meta(
                trial, pending_agent=None
            )
        context.current_trial = trial
        return None

    def request_extras(self, context, trial) -> dict:
        """Name the base configs, logs and checklist; list the in-flight patches."""
        trials = context.state.list_trials(context.scheduler.study_id)
        trial_dir = TrialDir(context.study_dir, trial.trial_id)
        context_files = {
            **recipe_config_paths(context),
            "training_log": str(trial_dir / "train.log"),
            "evaluation_log": str(trial_dir / "eval.log"),
            "training_metrics_csv": str(trial_dir / "training_metrics.csv"),
            "all_trials_dir": str(context.study_dir / "trials"),
        }
        checklist = context.recipe_dir / "src-checklist.md"
        if checklist.is_file():
            context_files["checklist"] = str(checklist)
        return {
            "inflight_patches": inflight_patches(trials, trial.trial_id),
            "context_files": context_files,
        }

    def failed(self, context, trial, response) -> StageResult:
        """Cancel the reservation and stop the study; ``atlas run`` resumes it later."""
        reason = f"Proposal agent failed after retries: {response.message}"
        result = cancel(context, trial, "failure", reason)
        context.scheduler.stop_study(reason, task="propose")
        result.payload["invalid_agent_response"] = True
        return result

    def finish(self, context, trial, status, message, reply: dict) -> StageResult:
        """Validate, dedupe and write the proposed configs."""
        return propose_configs(context, trial, reply)
