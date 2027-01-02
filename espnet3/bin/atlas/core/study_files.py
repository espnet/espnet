"""The files Atlas keeps in a study directory and in each trial directory."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import TYPE_CHECKING

from espnet3.bin.atlas.core.utils import save_yaml, write_csv, write_json

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.models import Trial


class StudyDir:
    """Paths of one study directory: its config, objective, notebook and markers."""

    def __init__(self, study_dir: Path) -> None:
        """Locate the study at ``study_dir`` (not created)."""
        self.path = Path(study_dir)

    def __truediv__(self, name: str) -> Path:
        """Return ``path / name``."""
        return self.path / name

    @property
    def config(self) -> Path:
        """Return the frozen study config, ``atlas.yaml``."""
        return self.path / "atlas.yaml"

    @property
    def graph(self) -> Path:
        """Return the frozen graph, ``graph.yaml``."""
        return self.path / "graph.yaml"

    @property
    def program(self) -> Path:
        """Return the objective, ``program.md``."""
        return self.path / "program.md"

    @property
    def knowledge_pack(self) -> Path:
        """Return the study notebook, ``knowledge/knowledge_pack.md``."""
        return self.path / "knowledge" / "knowledge_pack.md"

    @property
    def trial_history(self) -> Path:
        """Return the trial sheet, ``trials.csv``."""
        return self.path / "trials.csv"

    @property
    def stop_marker(self) -> Path:
        """Return the ``STOP`` file that halts the controller."""
        return self.path / "STOP"

    @property
    def trials(self) -> Path:
        """Return the directory holding one subdirectory per trial."""
        return self.path / "trials"

    @property
    def node_runs(self) -> Path:
        """Return the directory holding one subdirectory per node run."""
        return self.path / "node_runs"

    @property
    def ticks(self) -> Path:
        """Return the directory holding one subdirectory per controller tick job."""
        return self.path / "ticks"

    def trial(self, trial_id: str) -> "TrialDir":
        """Return the directory of ``trial_id`` (created on demand)."""
        return TrialDir(self.path, trial_id)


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

    @property
    def early_stop_request(self) -> Path:
        """Return the marker the trial supervisor watches to stop training."""
        return self.path / "EARLY_STOP_REQUESTED"

    @property
    def early_stop_note(self) -> Path:
        """Return the note explaining why the trial was stopped early."""
        return self.path / "EARLY_STOPPED.md"

    @property
    def early_stop_checked(self) -> Path:
        """Return the record of epochs at which the agent was already asked."""
        return self.path / "early_stop_checked.json"

    def early_stop_check(self, epoch: int) -> Path:
        """Return the artifact directory of the early-stop check at ``epoch``."""
        return self.path / "early_stop" / f"{epoch:06d}"

    def metrics_files(self) -> list[Path]:
        """Return the Lightning ``metrics.csv`` files of this trial, unsorted."""
        return list(self.path.glob("exp/csv_logs/**/metrics.csv"))

    def attempt(self, attempt_id: str) -> Path:
        """Return (and create) the directory of one attempt."""
        path = self.path / "attempts" / attempt_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_meta(self, trial: "Trial", hp_patch: dict | None = None, **extra) -> None:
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
        if role == "training":
            name = "config_patch.yaml"
        else:
            name = f"{role}_config_patch.yaml"
        save_yaml(self.path / name, patch, resolve=False)

    def write_note(self, name: str, title: str, **fields) -> Path:
        """Write a Markdown note: ``# title`` followed by ``- key: value`` lines."""
        lines = [f"# {title}", ""]
        for key, value in fields.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
        path = self.path / name
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def write_script(self, commands: list[list[str]], cwd: Path) -> Path:
        """Write ``train_eval.sh`` reproducing this attempt's commands."""
        lines = ["#!/usr/bin/env bash", "set -eo pipefail", f"cd {cwd}"]
        for command in commands:
            lines.append(" ".join(shlex.quote(str(part)) for part in command))
        path = self.path / "train_eval.sh"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    def write_json(self, name: str, data) -> Path:
        """Write ``data`` as pretty JSON into the trial directory."""
        return write_json(self.path / name, data)


def write_leaderboard(study_dir: Path, trials: list["Trial"], mode: str) -> Path:
    """Write ``leaderboard.csv`` of the scored ``trials`` ordered by ``mode``."""

    def score_of(trial: "Trial") -> float:
        return float(trial.score)

    scored = [trial for trial in trials if trial.score is not None]
    scored.sort(key=score_of, reverse=mode == "max")
    columns = ("rank", "trial_id", "score", "score_name", "status", "decision")
    rows = []
    for rank, trial in enumerate(scored, start=1):
        rows.append(
            {
                "rank": rank,
                "trial_id": trial.trial_id,
                "score": trial.score,
                "score_name": trial.score_name,
                "status": trial.status,
                "decision": trial.decision or "",
            }
        )
    path = study_dir / "leaderboard.csv"
    write_csv(path, columns, rows)
    return path


def write_best(study_dir: Path, best: "Trial | None") -> None:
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
