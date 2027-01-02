"""Run one trial: build its ``run.py`` commands and hand them to the scheduler."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.core.utils import modified_time, save_yaml
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.trial_files import TrialDir

#: The two command groups a default trial runs, with their ``run.py`` stages.
_GROUPS = (("train", ("train",)), ("eval", ("infer", "measure")))
_ROLES = ("training", "inference", "metrics")
_OUTCOME_MESSAGES = {
    "timeout": "Trial timed out",
    "early_stopped": "Trial early stopped",
}


def build_commands(
    context, trial_dir: TrialDir, attempt_dir: Path
) -> list[tuple[str, list[str]]]:
    """Return ``(group, argv)`` pairs: the recipe template, or train then eval."""
    configs = {role: trial_dir.resolved(role) for role in _ROLES}
    template = list(getattr(context.config.atlas.trial, "command_template", []) or [])
    if template:
        values = {
            "trial_config": str(configs["training"]),
            "trial_dir": str(trial_dir.path),
            "attempt_dir": str(attempt_dir),
            "recipe_dir": str(context.recipe_dir),
        }
        for role, path in configs.items():
            values[f"{role}_config"] = str(path)
        return [("train", [str(part).format(**values) for part in template])]
    config_arguments = []
    for role, path in configs.items():
        config_arguments += [f"--{role}_config", str(path)]
    extra_stages = list(context.current_trial.extra_stages or [])
    commands = []
    for group, stages in _GROUPS:
        group_stages = [*extra_stages, *stages] if group == "train" else list(stages)
        argv = [sys.executable, "run.py", "--stages", *group_stages, *config_arguments]
        commands.append((group, argv))
    return commands


def resume_config(trial_dir: TrialDir, attempt_dir: Path) -> Path | None:
    """Write an attempt config resuming from ``exp/last.ckpt`` if it exists."""
    if not trial_dir.last_ckpt.is_file():
        return None
    config = OmegaConf.load(trial_dir.resolved("training"))
    checkpoint = str(trial_dir.last_ckpt.resolve())
    OmegaConf.update(config, "fit.ckpt_path", checkpoint, force_add=True)
    path = attempt_dir / "resolved_training_config.yaml"
    OmegaConf.save(config, path)
    return path


class RunTrialStage(BaseStage):
    """Execute training and evaluation for one trial under scheduler supervision."""

    def run(self, context) -> StageResult:
        """Run the trial's commands; the scheduler supervises early stop and timeout."""
        trial = context.current_trial
        assert trial is not None
        trial_dir = TrialDir(context.study_dir, trial.trial_id)
        attempt_dir = trial_dir.attempt(context.attempt_id)
        commands = build_commands(context, trial_dir, attempt_dir)
        resumed = resume_config(trial_dir, attempt_dir)
        if resumed is not None:
            training = str(trial_dir.resolved("training"))
            commands = [
                (group, [str(resumed) if part == training else part for part in argv])
                for group, argv in commands
            ]
            context.logger.info(
                "Resuming %s from %s", trial.trial_id, trial_dir.last_ckpt
            )
        for lock in (trial_dir / "inference").glob(
            "**/split.*/lock"
        ):  # stale shard locks
            lock.unlink(missing_ok=True)
        trial_dir.write_script([argv for _, argv in commands], context.recipe_dir)
        save_yaml(
            attempt_dir / "job.yaml",
            {
                "trial_id": trial.trial_id,
                "attempt_id": context.attempt_id,
                "commands": [argv for _, argv in commands],
            },
        )
        trial.status = "running"
        trial.attempt_count += 1
        context.state.update_trial(trial)

        outcome, group, code = context.scheduler.run_trial_commands(
            trial.trial_id,
            [(group, trial_dir / f"{group}.log", argv) for group, argv in commands],
            cwd=context.recipe_dir,
            timeout=getattr(context.config.atlas.trial, "timeout_sec", None),
        )
        if outcome == "completed":
            trial.status = "completed"
            context.state.update_trial(trial)
            self._collect_outputs(trial_dir, attempt_dir)
            return StageResult(
                status="success",
                message="Trial completed",
                artifacts={
                    "train_log": str(trial_dir / "train.log"),
                    "eval_log": str(trial_dir / "eval.log"),
                    "training_metrics_csv": str(trial_dir / "training_metrics.csv"),
                    "metrics": str(trial_dir / "metrics.json"),
                },
            )
        if outcome != "early_stopped":  # early_stopped is set by the keypoint agent
            trial.status = "timeout" if outcome == "timeout" else "failed"
            context.state.update_trial(trial)
        message = _OUTCOME_MESSAGES.get(
            outcome, f"Stage '{group}' failed with exit code {code}"
        )
        return StageResult(
            status=outcome, message=message, payload={"failed_stage": group}
        )

    @staticmethod
    def _collect_outputs(trial_dir: TrialDir, attempt_dir: Path) -> None:
        """Copy the latest Lightning ``metrics.csv`` and ``metrics.json`` up a level."""
        metrics_files = sorted(
            (trial_dir / "exp").glob("csv_logs/**/metrics.csv"), key=modified_time
        )
        if metrics_files:
            shutil.copyfile(metrics_files[-1], trial_dir / "training_metrics.csv")
            shutil.copyfile(metrics_files[-1], attempt_dir / "training_metrics.csv")
        metrics = trial_dir / "inference" / "metrics.json"
        if metrics.exists():
            shutil.copyfile(metrics, trial_dir / "metrics.json")
