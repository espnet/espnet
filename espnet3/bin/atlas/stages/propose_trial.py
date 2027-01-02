"""Propose the next hyperparameter trial: the propose skill plus config resolution."""

from __future__ import annotations

from espnet3.bin.atlas.core.models import StageResult, Trial
from espnet3.bin.atlas.core.utils import read_optional
from espnet3.bin.atlas.stages.skill import SkillStage
from espnet3.bin.atlas.stages.trial_configs import (
    base_configs_markdown,
    cancel,
    inflight_patches,
    propose_configs,
)
from espnet3.bin.atlas.stages.trial_files import TrialDir

_BASE_CONFIG_NOTES = {
    "training": "training config",
    "inference": "Fixed inference config (immutable; do not propose patches)",
    "metrics": "Fixed metrics config (immutable; do not propose patches)",
}
_PREAMBLE = (
    "## Base configs\n"
    "Runtime keys (exp_dir, stats_dir, recipe_dir, data_dir, exp_tag, inference_dir) "
    "are injected automatically — do NOT include them in your patches.\n"
    "Locked training keys: trainer.max_epochs, dataloader.*, dataset.train, and "
    "dataset.valid. Do not propose patches for them.\n"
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
        """Add the base configs, the checklist and the in-flight patches."""
        trials = context.state.list_trials(context.scheduler.study_id)
        trial_dir = TrialDir(context.study_dir, trial.trial_id)
        extras = {
            "repo_context": _PREAMBLE
            + "\n"
            + base_configs_markdown(context, _BASE_CONFIG_NOTES),
            "inflight_patches": inflight_patches(trials, trial.trial_id),
            # The skill reads logs on demand instead of copying them into the prompt.
            "context_files": {
                "training_log": str(trial_dir / "train.log"),
                "evaluation_log": str(trial_dir / "eval.log"),
                "training_metrics_csv": str(trial_dir / "training_metrics.csv"),
                "all_trials_dir": str(context.study_dir / "trials"),
            },
        }
        checklist = context.recipe_dir / "src-checklist.md"
        if checklist.is_file():
            extras["context_files"]["checklist"] = str(checklist)
            extras["knowledge"] = "\n\n".join(
                [
                    read_optional(
                        context.study_dir / "knowledge" / "knowledge_pack.md"
                    ),
                    "## Required persistent checklist (read and update after a trial)",
                    f"Path: {checklist}",
                    checklist.read_text(encoding="utf-8"),
                ]
            )
        return extras

    def failed(self, context, trial, response) -> StageResult:
        """Cancel the reservation when the agent fails."""
        return cancel(
            context, trial, "failure", f"Proposal agent failed: {response.message}"
        )

    def finish(self, context, trial, status, message, reply: dict) -> StageResult:
        """Validate, dedupe and write the proposed configs."""
        return propose_configs(context, trial, reply)
