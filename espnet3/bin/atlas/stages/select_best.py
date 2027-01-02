"""Select and export the best trial."""

from __future__ import annotations

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.trial_files import write_best, write_leaderboard


class SelectBestStage(BaseStage):
    """Write ``leaderboard.csv`` and the best-trial files."""

    study_lock_name = "study_controller"

    def run(self, context) -> StageResult:
        """Rank the scored trials and export the best one."""
        trials = context.state.list_trials(context.scheduler.study_id)
        leaderboard = write_leaderboard(context.study_dir, trials, context.metric_mode)
        write_best(context.study_dir, context.best_trial())
        return StageResult(
            status="success",
            message="Best trial selected",
            artifacts={"leaderboard": str(leaderboard)},
        )
