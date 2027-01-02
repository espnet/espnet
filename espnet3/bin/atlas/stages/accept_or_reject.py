"""Accept or reject a trial relative to the current best."""

from __future__ import annotations

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.core.state import is_better
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.trial_files import TrialDir


class AcceptOrRejectStage(BaseStage):
    """Compare the latest score with the best known score."""

    study_lock_name = "study_controller"

    def run(self, context) -> StageResult:
        """Accept the trial as the new best, or reject it, and write ``decision.md``."""
        trial = context.current_trial
        assert trial is not None
        best = context.best_trial()
        previous = context.best_trial(exclude=trial.trial_id)
        accepted = (
            best is None
            or best.trial_id == trial.trial_id
            or is_better(trial.score, best.score, context.metric_mode)
        )
        trial.status = trial.decision = "accepted" if accepted else "rejected"
        if accepted:
            context.state.set_best_trial(context.scheduler.study_id, trial.trial_id)
        message = (
            "Improved current best score."
            if accepted
            else "Did not improve current best score."
        )
        path = TrialDir(context.study_dir, trial.trial_id).write_note(
            "decision.md",
            f"Decision: {trial.decision}",
            trial=trial.trial_id,
            score=trial.score,
            best_before=previous.score if previous else "n/a",
            note=message,
        )
        context.state.update_trial(trial)
        return StageResult(
            status=trial.decision, message=message, artifacts={"decision": str(path)}
        )
