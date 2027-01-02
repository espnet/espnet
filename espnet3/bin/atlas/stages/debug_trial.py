"""Debug a failed trial: the debug skill plus applying its config fix."""

from __future__ import annotations

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.core.utils import read_optional
from espnet3.bin.atlas.resources import load_prompt
from espnet3.bin.atlas.stages.skill import SkillStage
from espnet3.bin.atlas.stages.trial_configs import (
    ROLES,
    apply_debug_fix,
    base_config_text,
    failed_stage,
)
from espnet3.bin.atlas.stages.trial_files import TrialDir


class DebugTrialStage(SkillStage):
    """Show the failure evidence to the debug skill and apply its retry fix."""

    study_lock_name = None

    def _retry_available(self, context, trial) -> bool:
        """Whether the trial may be attempted again."""
        limit = int(getattr(context.config.atlas.trial, "max_attempts", 0) or 0)
        return limit <= 0 or trial.attempt_count < limit

    def request_extras(self, context, trial) -> dict:
        """Point the skill at the logs and show the configs that actually ran."""
        trial_dir = TrialDir(context.study_dir, trial.trial_id)
        logs = {
            "training_log": str(trial_dir / "train.log"),
            "evaluation_log": str(trial_dir / "eval.log"),
            "resolved_inference_config": str(trial_dir.resolved("inference")),
        }
        if trial.attempt_count > 0:
            attempt = trial_dir / "attempts" / f"attempt_{trial.attempt_count:06d}"
            logs["attempt_stdout"] = str(attempt / "stdout.log")
            logs["attempt_stderr"] = str(attempt / "stderr.log")
        stage = failed_stage(context, trial)
        base_configs = {
            f"{role}_config": base_config_text(context, role) for role in ROLES
        }
        repo_context = load_prompt(
            "debug_repo_context",
            trial_id=trial.trial_id,
            status=trial.status,
            patch=trial.config_patch,
            resolved_training=read_optional(trial_dir.resolved("training"))
            or "(missing)",
            resolved_inference=read_optional(trial_dir.resolved("inference"))
            or "(missing)",
            last_attempt=f"failed command group: {stage}" if stage else "(no record)",
            base_configs=load_prompt("debug_base_configs", **base_configs),
        )
        return {"repo_context": repo_context, "context_files": logs}

    def failed(self, context, trial, response) -> StageResult:
        """Retry unchanged while attempts remain, else reflect."""
        if self._retry_available(context, trial):
            message = "Debug agent failed; retrying the same trial without a fix."
            next_node = "run_trial"
        else:
            message = "Debug agent failed and the trial attempt limit was reached."
            next_node = "reflect"
        return StageResult(
            status="continue",
            message=message,
            next_node=next_node,
            payload={"trial_id": trial.trial_id},
        )

    def finish(self, context, trial, status, message, reply: dict) -> StageResult:
        """Record the diagnosis, apply the fix and decide whether to retry."""
        retry = self._retry_available(context, trial)
        fix = apply_debug_fix(context, trial, reply)
        has_fix = bool(fix["patch"] or fix["inference"] or fix["files_modified"])
        should_retry = bool(reply.get("should_retry", has_fix))
        note = TrialDir(context.study_dir, trial.trial_id).write_note(
            "debug.md",
            "Debug Result",
            root_cause=reply.get("root_cause", ""),
            fix_strategy=reply.get("fix_strategy", ""),
            files_modified=fix["files_modified"],
            removed_training_keys=fix["removed_training_keys"],
            removed_inference_keys=fix["removed_inference_keys"],
            should_retry=should_retry,
        )
        trial.reflection = (
            trial.reflection + "\n\n" + note.read_text(encoding="utf-8")
        ).strip()
        context.state.update_trial(trial)

        def result(status, message, next_node) -> StageResult:
            return StageResult(
                status=status,
                message=message,
                next_node=next_node,
                payload={"trial_id": trial.trial_id},
                artifacts={"debug": str(note)},
            )

        if not retry:
            message = f"Debug finished; {trial.trial_id} reached its attempt limit."
            return result("continue", message, "reflect")
        if reply.get("should_retry") is False:
            message = "Debug declined retry for unrecoverable failure."
            return result("continue", message, "reflect")
        if not has_fix:
            message = "Debug found no fix; retrying the same trial unchanged."
            return result("success", message, "run_trial")
        message = f"Debug fix applied to {trial.trial_id}; retrying as next attempt."
        # A source edit lets the graph decide the retry route.
        return result(
            "success", message, None if fix["files_modified"] else "run_trial"
        )
