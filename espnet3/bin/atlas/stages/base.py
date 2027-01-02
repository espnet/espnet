"""Atlas stage base class."""

from __future__ import annotations

from abc import ABC, abstractmethod

from filelock import FileLock

from espnet3.bin.atlas.core.models import StageResult
from espnet3.bin.atlas.core.utils import get_utc_now, write_text_atomically


class BaseStage(ABC):
    """Base class implementing idempotent, optionally lock-guarded stage execution."""

    study_lock_name: str | None = None
    """Name of the study-wide lock file to hold while running, or ``None``
    to run without a lock."""

    def execute(self, context) -> StageResult:
        """Run this stage once, idempotently, caching the result on disk."""
        marker_dir = context.get_artifact_dir()
        marker_dir.mkdir(parents=True, exist_ok=True)
        success_path = marker_dir / ".stage_success.json"
        failure_path = marker_dir / ".stage_failure.json"
        started_path = marker_dir / ".stage_started.json"
        force = bool(context.config.get("force", False))
        lock_path = (
            context.study_dir / f".lock_{self.study_lock_name}"
            if self.study_lock_name is not None
            else marker_dir / ".lock_run"
        )
        with FileLock(lock_path):
            if success_path.exists() and not force:
                return StageResult.from_json(success_path.read_text(encoding="utf-8"))
            if force and success_path.exists():
                success_path.unlink()
            write_text_atomically(started_path, f'{{"started_at": "{get_utc_now()}"}}')
            result = self.run(context)
            target = success_path
            if result.status in {"failure", "timeout", "retry"}:
                target = failure_path
            write_text_atomically(target, result.to_json())
            return result

    @abstractmethod
    def run(self, context) -> StageResult:
        """Run this stage's logic once; subclasses must implement it."""
