"""Study reports: the ``trials.csv`` sheet."""

from __future__ import annotations

from pathlib import Path

from filelock import FileLock

from espnet3.bin.atlas.core.study_files import StudyDir
from espnet3.bin.atlas.core.utils import flatten_dict, write_csv


def sync_trials_csv(state, study_dir: Path, study_id: str) -> None:
    """Regenerate the study's ``trials.csv`` from its trial records."""
    identity = (
        "trial_id",
        "status",
        "parent_trial_id",
        "score",
        "score_name",
        "decision",
        "resolved_config_path",
    )
    rationale = ("rationale", "expected_effect", "risk")
    history = ("attempt_count", "created_at", "updated_at")
    study_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(study_dir / ".trials-report.lock"):
        trials = state.list_trials(study_id)
        patch_keys = sorted({key for trial in trials for key in trial.config_patch})
        metric_keys = sorted(
            {key for trial in trials for key in flatten_dict(trial.metrics or {})}
        )
        rows = []
        for trial in trials:
            flat_metrics = flatten_dict(trial.metrics or {})
            row = {}
            for name in (*identity, *rationale, *history):
                value = getattr(trial, name)
                row[name] = "" if value is None else value
            row["reflection_summary"] = trial.reflection
            row["next_suggestion"] = trial.next_suggestion
            for key in patch_keys:
                row[f"patch.{key}"] = trial.config_patch.get(key, "")
            for key in metric_keys:
                row[f"metric.{key}"] = flat_metrics.get(key, "")
            rows.append(row)
        fieldnames = (
            *identity,
            *(f"patch.{key}" for key in patch_keys),
            *rationale,
            *(f"metric.{key}" for key in metric_keys),
            *history,
            "reflection_summary",
            "next_suggestion",
        )
        write_csv(StudyDir(study_dir).trial_history, fieldnames, rows)
