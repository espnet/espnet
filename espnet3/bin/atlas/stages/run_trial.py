"""Run one trial: build its ``run.py`` commands and hand them to the scheduler."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.core.utils import save_yaml
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.trial_files import TrialDir

#: (log file, stages) of the two command groups a default trial runs.
_GROUPS = (("train", ("train",)), ("eval", ("infer", "measure")))


def build_commands(
    context, td: TrialDir, attempt_dir: Path
) -> list[tuple[str, list[str]]]:
    """Return ``(group, argv)`` pairs: the recipe template, or train then eval."""
    configs = {role: td.resolved(role) for role in ("training", "inference", "metrics")}
    template = list(getattr(context.config.atlas.trial, "command_template", []) or [])
    if template:
        values = {
            "trial_config": str(configs["training"]),
            **{f"{role}_config": str(path) for role, path in configs.items()},
            "trial_dir": str(td.path),
            "attempt_dir": str(attempt_dir),
            "recipe_dir": str(context.recipe_dir),
        }
        return [("train", [str(part).format(**values) for part in template])]
    extra = list(context.current_trial.extra_stages or [])
    flags = [f"--{role}_config" for role in configs]
    argv = [sys.executable, "run.py", "--stages"]
    return [
        (
            group,
            argv
            + [*(extra if group == "train" else []), *stages]
            + [
                item for pair in zip(flags, map(str, configs.values())) for item in pair
            ],
        )
        for group, stages in _GROUPS
    ]


def resume_config(td: TrialDir, attempt_dir: Path) -> Path | None:
    """Write an attempt config resuming from ``exp/last.ckpt`` if it exists."""
    if not td.last_ckpt.is_file():
        return None
    config = OmegaConf.load(td.resolved("training"))
    OmegaConf.update(
        config, "fit.ckpt_path", str(td.last_ckpt.resolve()), force_add=True
    )
    path = attempt_dir / "resolved_training_config.yaml"
    OmegaConf.save(config, path)
    return path


class RunTrialStage(BaseStage):
    """Execute training and evaluation for one trial under scheduler supervision."""

    def run(self, context) -> StageResult:
        """Run the trial's commands; the scheduler supervises early stop and timeout."""
        trial = context.current_trial
        assert trial is not None
        td = TrialDir(context.study_dir, trial.trial_id)
        attempt_dir = td.attempt(context.attempt_id)
        commands = build_commands(context, td, attempt_dir)
        resumed = resume_config(td, attempt_dir)
        if resumed is not None:
            training = str(td.resolved("training"))
            commands = [
                (g, [str(resumed) if p == training else p for p in c])
                for g, c in commands
            ]
            context.logger.info("Resuming %s from %s", trial.trial_id, td.last_ckpt)
        for lock in (td / "inference").glob("**/split.*/lock"):  # stale shard locks
            lock.unlink(missing_ok=True)
        td.write_script([c for _, c in commands], context.recipe_dir)
        save_yaml(
            attempt_dir / "job.yaml",
            {
                "trial_id": trial.trial_id,
                "attempt_id": context.attempt_id,
                "commands": [c for _, c in commands],
            },
        )
        trial.status = "running"
        trial.attempt_count += 1
        context.state.update_trial(trial)

        outcome, group, code = context.scheduler.run_trial_commands(
            trial.trial_id,
            [(group, td / f"{group}.log", argv) for group, argv in commands],
            cwd=context.recipe_dir,
            timeout=getattr(context.config.atlas.trial, "timeout_sec", None),
        )
        if outcome == "completed":
            trial.status = "completed"
            context.state.update_trial(trial)
            self._collect_outputs(td, attempt_dir)
            return StageResult(
                status="success",
                message="Trial completed",
                artifacts={
                    "train_log": str(td / "train.log"),
                    "eval_log": str(td / "eval.log"),
                    "training_metrics_csv": str(td / "training_metrics.csv"),
                    "metrics": str(td / "metrics.json"),
                },
            )
        if outcome != "early_stopped":  # early_stopped is set by the keypoint agent
            trial.status = "timeout" if outcome == "timeout" else "failed"
            context.state.update_trial(trial)
        messages = {
            "timeout": "Trial timed out",
            "early_stopped": "Trial early stopped",
            "failure": f"Stage '{group}' failed with exit code {code}",
        }
        return StageResult(
            status=outcome, message=messages[outcome], payload={"failed_stage": group}
        )

    @staticmethod
    def _collect_outputs(td: TrialDir, attempt_dir: Path) -> None:
        """Copy the latest Lightning ``metrics.csv`` and ``metrics.json`` up a level."""
        csvs = sorted(
            (td / "exp").glob("csv_logs/**/metrics.csv"),
            key=lambda p: p.stat().st_mtime,
        )
        if csvs:
            shutil.copyfile(csvs[-1], td / "training_metrics.csv")
            shutil.copyfile(csvs[-1], attempt_dir / "training_metrics.csv")
        metrics = td / "inference" / "metrics.json"
        if metrics.exists():
            shutil.copyfile(metrics, td / "metrics.json")
