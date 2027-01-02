"""CSV-backed Atlas state: one JSON-encoded CSV table per record type."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from filelock import FileLock

from espnet3.bin.atlas.core.models import JobRecord, StageResult, Study, Trial
from espnet3.bin.atlas.core.reports import sync_trials_csv
from espnet3.bin.atlas.core.utils import get_utc_now, write_text_atomically

TABLES = ("studies", "trials", "node_runs", "jobs", "events")
_KEYS = {
    "studies": "study_id",
    "trials": "trial_id",
    "node_runs": "run_id",
    "jobs": "job_id",
    "events": "id",
}
_TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled", "timeout"})
_ACTIVE_JOB_STATUSES = frozenset(
    {"submitting", "submitted", "pending", "running", "unknown"}
)
_OPEN_RUN_STATUSES = frozenset({"pending", "running"})
# Trial fields stored as JSON text in their own CSV column.
_TRIAL_JSON_FIELDS = {
    "config_patch": "config_patch_json",
    "metrics": "metrics_json",
    "extra_stages": "extra_stages_json",
}


def _parse_utc(text: str) -> datetime:
    """Parse an ISO timestamp, assuming UTC when no zone is given."""
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class StateStore:
    """Persist study state in one CSV file per table under the study directory."""

    def __init__(self, path: Path):
        """Open (or create) the state store of the study directory ``path``."""
        self.study_dir = Path(path)
        self.study_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.study_dir / ".state.lock"

    # ------------------------------------------------------------ table I/O
    def _read_unlocked(self, table: str) -> list[dict]:
        """Read and JSON-decode every row of ``table`` without locking."""
        path = self.study_dir / f"state_{table}.csv"
        if not path.exists():
            return []
        csv.field_size_limit(max(csv.field_size_limit(), path.stat().st_size))
        with path.open(newline="", encoding="utf-8") as f:
            return [
                {key: json.loads(value) for key, value in row.items() if value != ""}
                for row in csv.DictReader(f)
            ]

    def _write_unlocked(self, table: str, rows: list[dict]) -> None:
        """Atomically overwrite ``table`` with JSON-encoded ``rows``."""
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v, ensure_ascii=False) for k, v in row.items()}
            )
        write_text_atomically(self.study_dir / f"state_{table}.csv", buffer.getvalue())

    def _rows(self, table: str, where: Callable[[dict], bool] = lambda r: True):
        """Return the rows of ``table`` matching ``where``, under the lock."""
        with FileLock(self.lock_path):
            return [r for r in self._read_unlocked(table) if where(r)]

    def _row(self, table: str, key: str) -> dict | None:
        """Return the row of ``table`` whose primary key is ``key``, or ``None``."""
        return next(iter(self._rows(table, lambda r: r[_KEYS[table]] == key)), None)

    def _upsert(self, table: str, value: dict) -> None:
        """Replace (or add) the row of ``table`` sharing ``value``'s primary key."""
        key = _KEYS[table]
        with FileLock(self.lock_path):
            rows = [r for r in self._read_unlocked(table) if r[key] != value[key]]
            self._write_unlocked(table, [*rows, dict(value)])

    def _update(
        self, table: str, key: str, changes: dict, only_if: Callable | None = None
    ) -> bool:
        """Merge ``changes`` into the row keyed ``key``; return whether it changed."""
        with FileLock(self.lock_path):
            rows = self._read_unlocked(table)
            for row in rows:
                if row[_KEYS[table]] == key and (only_if is None or only_if(row)):
                    row.update(changes)
                    self._write_unlocked(table, rows)
                    return True
        return False

    # -------------------------------------------------------------- studies
    def create_or_load_study(self, study_id: str, study_dir: Path) -> Study:
        """Return the study record, creating it as ``initialized`` if missing."""
        with FileLock(self.lock_path):
            rows = self._read_unlocked("studies")
            for row in rows:
                if row["study_id"] == study_id:
                    return Study(**row)
            now = get_utc_now()
            study = Study(study_id, str(study_dir), "initialized", now, now)
            self._write_unlocked("studies", [*rows, asdict(study)])
            return study

    def list_studies(self) -> list[Study]:
        """Return every study recorded in this directory."""
        return [Study(**row) for row in self._rows("studies")]

    def get_study(self, study_id: str) -> Study:
        """Return the study record, raising ``StopIteration`` if it does not exist."""
        return Study(
            **next(iter(self._rows("studies", lambda r: r["study_id"] == study_id)))
        )

    def _update_study(self, study_id: str, **changes) -> None:
        """Merge ``changes`` into the study row and bump ``updated_at``."""
        self._update("studies", study_id, {**changes, "updated_at": get_utc_now()})

    def update_study_status(self, study_id: str, status: str) -> None:
        """Set the study's lifecycle status."""
        self._update_study(study_id, status=status)

    def get_agent_session_id(self, study_id: str) -> str | None:
        """Return the study's persisted coding-agent session id, if any."""
        return self.get_study(study_id).agent_session_id

    def set_agent_session_id(self, study_id: str, session_id: str) -> None:
        """Persist the study's coding-agent session id."""
        self._update_study(study_id, agent_session_id=session_id)

    def is_agent_context_initialized(self, study_id: str) -> bool:
        """Return whether the agent has already seen the study's full context."""
        return self.get_study(study_id).is_agent_context_initialized

    def mark_agent_context_initialized(self, study_id: str) -> None:
        """Record that the agent has seen the study's full context."""
        self._update_study(study_id, is_agent_context_initialized=True)

    def set_best_trial(self, study_id: str, trial_id: str) -> None:
        """Record the study's current best trial."""
        self._update_study(study_id, current_best_trial_id=trial_id)

    # --------------------------------------------------------------- trials
    @staticmethod
    def _row_to_trial(row: dict) -> Trial:
        """Decode a ``trials`` CSV row into a ``Trial``."""
        values = {k: v for k, v in row.items() if k not in _TRIAL_JSON_FIELDS.values()}
        for field, column in _TRIAL_JSON_FIELDS.items():
            values[field] = json.loads(row.get(column) or "null")
        values = {f.name: values.get(f.name) for f in fields(Trial)}
        if values["resolved_config_path"]:
            values["resolved_config_path"] = Path(values["resolved_config_path"])
        for name in (
            "rationale",
            "expected_effect",
            "risk",
            "reflection",
            "next_suggestion",
        ):
            values[name] = values[name] or ""
        values["attempt_count"] = int(values["attempt_count"] or 0)
        values["recovery_active"] = bool(values["recovery_active"])
        values["config_patch"] = values["config_patch"] or {}
        values["metrics"] = values["metrics"] or {}
        values["extra_stages"] = values["extra_stages"] or []
        return Trial(**values)

    @staticmethod
    def _trial_to_row(trial: Trial) -> dict:
        """Encode a ``Trial`` as a ``trials`` CSV row."""
        row = asdict(trial)
        row["resolved_config_path"] = (
            str(trial.resolved_config_path) if trial.resolved_config_path else None
        )
        for field, column in _TRIAL_JSON_FIELDS.items():
            row[column] = json.dumps(row.pop(field), ensure_ascii=False)
        return row

    def create_trial(self, trial: Trial) -> Trial:
        """Persist a new trial and refresh ``trials.csv``."""
        self._upsert("trials", self._trial_to_row(trial))
        sync_trials_csv(self, self.study_dir, trial.study_id)
        return trial

    def update_trial(self, trial: Trial) -> None:
        """Persist the trial's current fields, bumping its ``updated_at``."""
        trial.updated_at = get_utc_now()
        self.create_trial(trial)

    def get_trial(self, trial_id: str) -> Trial:
        """Return one trial, raising ``StopIteration`` if it does not exist."""
        return self._row_to_trial(
            next(iter(self._rows("trials", lambda r: r["trial_id"] == trial_id)))
        )

    def list_trials(self, study_id: str, status: str | None = None) -> list[Trial]:
        """List the study's trials (optionally of one status) in creation order."""
        rows = self._rows(
            "trials",
            lambda r: r["study_id"] == study_id and status in (None, r["status"]),
        )
        rows.sort(key=lambda r: (r["created_at"], r["trial_id"]))
        return [self._row_to_trial(r) for r in rows]

    def get_best_trial(
        self,
        study_id: str,
        metric: str,
        mode: str,
        exclude_trial_id: str | None = None,
    ) -> Trial | None:
        """Return the trial with the lowest (``min``) or highest (``max``) score."""
        if mode not in ("min", "max"):
            raise ValueError(f"metric.mode must be 'min' or 'max', got {mode!r}")
        scored = [
            t
            for t in self.list_trials(study_id)
            if t.score is not None
            and t.score_name == metric
            and t.trial_id != exclude_trial_id
        ]
        pick = max if mode == "max" else min
        return pick(scored, key=lambda t: float(t.score)) if scored else None

    # ------------------------------------------------------------ node runs
    def create_node_run(
        self,
        run_id: str,
        study_id: str,
        node_name: str,
        trial_id: str | None = None,
        attempt: int = 0,
    ) -> None:
        """Create a ``pending`` node run."""
        self._upsert(
            "node_runs",
            {
                "run_id": run_id,
                "study_id": study_id,
                "node_name": node_name,
                "trial_id": trial_id,
                "status": "pending",
                "attempt": attempt,
                "started_at": None,
                "finished_at": None,
                "result_status": None,
                "result_payload_json": None,
                "slurm_job_id": None,
                "local_pid": None,
            },
        )

    def _update_node_run(self, run_id: str, **changes) -> None:
        """Merge ``changes`` into one node run."""
        self._update("node_runs", run_id, changes)

    def claim_pending_node_run(self, run_id: str) -> bool:
        """Atomically move a ``pending`` node run to ``running``."""
        return self._update(
            "node_runs",
            run_id,
            {"status": "running", "started_at": get_utc_now()},
            only_if=lambda row: row["status"] == "pending",
        )

    def begin_node_run(self, run_id: str, pid: int | None = None) -> None:
        """Mark a node run ``running`` and record its start time and local pid."""
        self._update_node_run(
            run_id, status="running", started_at=get_utc_now(), local_pid=pid
        )

    def finish_node_run(self, run_id: str, result: StageResult) -> bool:
        """Finish an open node run with ``result``; ``False`` if already finished."""
        failed = result.status in {"failure", "timeout", "retry"}
        return self._update(
            "node_runs",
            run_id,
            {
                "status": "failed" if failed else "completed",
                "finished_at": get_utc_now(),
                "result_status": result.status,
                "result_payload_json": result.to_json(),
            },
            only_if=lambda row: row["status"] in _OPEN_RUN_STATUSES,
        )

    def get_pending_node_runs(self, study_id: str) -> list[dict]:
        """List the study's ``pending`` node runs ordered by run id."""
        return sorted(
            self._rows(
                "node_runs",
                lambda r: r["study_id"] == study_id and r["status"] == "pending",
            ),
            key=lambda r: r["run_id"],
        )

    def get_node_run(self, run_id: str) -> dict | None:
        """Return one node run row, or ``None``."""
        return self._row("node_runs", run_id)

    def list_node_runs(self, study_id: str) -> list[dict]:
        """List all of the study's node runs ordered by run id."""
        return sorted(
            self._rows("node_runs", lambda r: r["study_id"] == study_id),
            key=lambda r: r["run_id"],
        )

    # ----------------------------------------------------------------- jobs
    @staticmethod
    def _row_to_job(row: dict) -> JobRecord:
        """Decode a ``jobs`` CSV row into a ``JobRecord``."""
        return JobRecord(**{k: v for k, v in row.items() if k != "id"})

    def create_job(self, job: JobRecord) -> None:
        """Persist a new job record."""
        self._upsert("jobs", asdict(job))

    def update_job_status(
        self,
        job_id: str,
        status: str,
        external_id: str | None = None,
        backend: str | None = None,
    ) -> None:
        """Update a job's status and, once known, its backend and external id."""
        with FileLock(self.lock_path):
            rows = self._read_unlocked("jobs")
            for row in rows:
                if row["job_id"] != job_id:
                    continue
                if row.get("status") in _TERMINAL_JOB_STATUSES and (
                    status not in _TERMINAL_JOB_STATUSES
                ):
                    row["external_id"] = row.get("external_id") or external_id
                    row["backend"] = row.get("backend") or backend
                    continue
                row["status"] = status
                row["external_id"] = external_id or row.get("external_id")
                if backend is not None:
                    row["backend"] = backend
                row["updated_at"] = get_utc_now()
            self._write_unlocked("jobs", rows)

    def list_jobs(self, study_id: str, job_type: str | None = None) -> list[JobRecord]:
        """List the study's jobs (optionally of one type) in creation order."""
        rows = self._rows(
            "jobs",
            lambda r: r["study_id"] == study_id and job_type in (None, r["job_type"]),
        )
        rows.sort(key=lambda r: r["created_at"])
        return [self._row_to_job(r) for r in rows]

    def list_active_jobs(self, study_id: str) -> list[JobRecord]:
        """List the study's jobs that are not in a terminal status."""
        return [j for j in self.list_jobs(study_id) if j.status in _ACTIVE_JOB_STATUSES]

    def find_job_by_node_run(self, node_run_id: str) -> JobRecord | None:
        """Return the most recently created job of a node run, if any."""
        rows = self._rows("jobs", lambda r: r.get("node_run_id") == node_run_id)
        if not rows:
            return None
        latest = max(enumerate(rows), key=lambda item: (item[1]["created_at"], item[0]))
        return self._row_to_job(latest[1])

    def compute_trial_gpu_hours(self, study_id: str) -> float:
        """Sum GPU-hours of the study's trial node runs (elapsed hours x GPUs)."""
        gpus_by_run: dict[str, tuple[str, int]] = {}
        for job in self._rows("jobs", lambda r: r.get("study_id") == study_id):
            if not job.get("node_run_id"):
                continue
            try:
                res = json.loads(job.get("resources_json") or "{}") or {}
            except json.JSONDecodeError:
                res = {}
            gpus = max(0, int(res.get("gpus") or 1)) * max(
                1, int(res.get("nodes") or 1)
            )
            created = str(job.get("created_at") or "")
            run_id = str(job["node_run_id"])
            if run_id not in gpus_by_run or created >= gpus_by_run[run_id][0]:
                gpus_by_run[run_id] = (created, gpus)
        now = datetime.now(timezone.utc)
        total = 0.0
        for run in self._rows("node_runs", lambda r: r["study_id"] == study_id):
            if run.get("trial_id") is None or not run.get("started_at"):
                continue
            end = _parse_utc(run["finished_at"]) if run.get("finished_at") else now
            hours = max(
                0.0, (end - _parse_utc(run["started_at"])).total_seconds() / 3600
            )
            total += hours * gpus_by_run.get(str(run["run_id"]), ("", 1))[1]
        return total

    # --------------------------------------------------------------- events
    def list_events(self, study_id: str) -> list[dict]:
        """List the study's events ordered by id."""
        rows = self._rows("events", lambda r: r["study_id"] == study_id)
        return sorted(rows, key=lambda r: int(r.get("id") or 0))

    def append_event(self, study_id: str, event_type: str, payload: dict) -> None:
        """Append one timestamped event to the study's log."""
        with FileLock(self.lock_path):
            rows = self._read_unlocked("events")
            rows.append(
                {
                    "id": len(rows) + 1,
                    "study_id": study_id,
                    "timestamp": get_utc_now(),
                    "event_type": event_type,
                    "payload_json": json.dumps(
                        payload, ensure_ascii=False, default=str
                    ),
                }
            )
            self._write_unlocked("events", rows)
