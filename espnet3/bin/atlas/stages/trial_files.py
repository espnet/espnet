"""The files Atlas writes into a trial directory and the study directory."""

from __future__ import annotations

import json
from pathlib import Path

from espnet3.bin.atlas.core.models import Trial
from espnet3.bin.atlas.core.utils import save_yaml, write_csv

_LEADERBOARD_COLUMNS = ("rank", "trial_id", "score", "score_name", "status", "decision")


class TrialDir:
    """Paths of one trial directory plus its metadata and note writers."""

    def __init__(self, study_dir: Path, trial_id: str) -> None:
        """Locate ``study_dir/trials/<trial_id>`` (created on demand)."""
        self.path = Path(study_dir) / "trials" / trial_id
        self.path.mkdir(parents=True, exist_ok=True)

    def __truediv__(self, name: str) -> Path:
        """Return ``path / name``."""
        return self.path / name

    def resolved(self, role: str) -> Path:
        """Return the resolved config path of ``role`` (training/inference/metrics)."""
        return self.path / f"resolved_{role}_config.yaml"

    @property
    def last_ckpt(self) -> Path:
        """Return the training checkpoint Lightning resumes from."""
        return self.path / "exp" / "last.ckpt"

    def attempt(self, attempt_id: str) -> Path:
        """Return (and create) the directory of one attempt."""
        path = self.path / "attempts" / attempt_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_meta(self, trial: Trial, hp_patch: dict | None = None, **extra) -> None:
        """Write ``trial.yaml``: the trial's state for humans and agents."""
        meta = {
            "trial_id": trial.trial_id,
            "status": trial.status,
            "config_patch": hp_patch if hp_patch is not None else trial.config_patch,
            "rationale": trial.rationale,
            "expected_effect": trial.expected_effect,
            "risk": trial.risk,
            "extra_stages": trial.extra_stages,
            "codex_thread_id": trial.codex_thread_id,
            **extra,
        }
        save_yaml(self.path / "trial.yaml", meta, resolve=False)

    def write_patch(self, patch: dict, role: str = "training") -> None:
        """Write the agent's patch of ``role`` (``config_patch.yaml`` for training)."""
        name = (
            "config_patch.yaml" if role == "training" else f"{role}_config_patch.yaml"
        )
        save_yaml(self.path / name, patch, resolve=False)

    def write_note(self, name: str, title: str, **fields) -> Path:
        """Write a Markdown note: ``# title`` followed by ``- key: value`` lines."""
        lines = [f"# {title}", "", *(f"- {k}: {v}" for k, v in fields.items()), ""]
        path = self.path / name
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def write_script(self, commands: list[list[str]], cwd: Path) -> Path:
        """Write ``train_eval.sh`` reproducing this attempt's commands."""
        import shlex

        lines = ["#!/usr/bin/env bash", "set -eo pipefail", f"cd {cwd}"]
        lines += [" ".join(shlex.quote(str(p)) for p in c) for c in commands]
        path = self.path / "train_eval.sh"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    def write_json(self, name: str, data) -> Path:
        """Write ``data`` as pretty JSON into the trial directory."""
        path = self.path / name
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path


def write_leaderboard(study_dir: Path, trials: list[Trial], mode: str) -> Path:
    """Write ``leaderboard.csv`` of the scored ``trials`` ordered by ``mode``."""
    scored = sorted(
        (t for t in trials if t.score is not None),
        key=lambda t: float(t.score),
        reverse=mode == "max",
    )
    rows = [
        {
            "rank": rank,
            "trial_id": t.trial_id,
            "score": t.score,
            "score_name": t.score_name,
            "status": t.status,
            "decision": t.decision or "",
        }
        for rank, t in enumerate(scored, start=1)
    ]
    path = study_dir / "leaderboard.csv"
    write_csv(path, _LEADERBOARD_COLUMNS, rows)
    return path


def write_best(study_dir: Path, best: Trial | None) -> None:
    """Write ``best_trial.yaml`` and copy the best resolved config, or remove it."""
    best_config = study_dir / "best_config.yaml"
    if best is None:
        best_config.unlink(missing_ok=True)
        return
    save_yaml(
        study_dir / "best_trial.yaml",
        {
            "trial_id": best.trial_id,
            "score": best.score,
            "score_name": best.score_name,
            "config_patch": best.config_patch,
        },
    )
    source = best.resolved_config_path
    if source is not None and source.exists():
        best_config.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        best_config.unlink(missing_ok=True)
