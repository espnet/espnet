"""Study reports: the ``trials.csv`` sheet."""

from __future__ import annotations

from pathlib import Path

from filelock import FileLock

from espnet3.bin.atlas.core.utils import flatten_dict, write_csv

_HEAD = (
    "trial_id",
    "status",
    "parent_trial_id",
    "score",
    "score_name",
    "decision",
    "resolved_config_path",
)
_MID = ("rationale", "expected_effect", "risk")
_TAIL = ("attempt_count", "created_at", "updated_at", "reflection", "next_suggestion")


def sync_trials_csv(state, study_dir: Path, study_id: str) -> None:
    """Regenerate ``study_dir/trials.csv`` from a study's trial records."""
    study_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(study_dir / ".trials-report.lock"):
        trials = state.list_trials(study_id)
        patch_keys = sorted({k for t in trials for k in t.config_patch})
        metric_keys = sorted({k for t in trials for k in flatten_dict(t.metrics or {})})
        rows = []
        for trial in trials:
            flat = flatten_dict(trial.metrics or {})
            row = {
                name: "" if getattr(trial, name) is None else getattr(trial, name)
                for name in (*_HEAD, *_MID, *_TAIL)
            }
            row["reflection_summary"] = row.pop("reflection")
            row.update(
                {f"patch.{k}": trial.config_patch.get(k, "") for k in patch_keys}
            )
            row.update({f"metric.{k}": flat.get(k, "") for k in metric_keys})
            rows.append(row)
        fieldnames = (
            *_HEAD,
            *(f"patch.{k}" for k in patch_keys),
            *_MID,
            *(f"metric.{k}" for k in metric_keys),
            *_TAIL[:3],
            "reflection_summary",
            "next_suggestion",
        )
        write_csv(study_dir / "trials.csv", fieldnames, rows)
