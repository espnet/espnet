"""CSV-backed Atlas state: one JSON-encoded CSV table per record type."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from operator import itemgetter
from pathlib import Path
from typing import Callable

from filelock import FileLock

from espnet3.bin.atlas.core.models import (
    ACTIVE_JOB_STATUSES,
    OPEN_RUN_STATUSES,
    TERMINAL_JOB_STATUSES,
    JobRecord,
    StageResult,
    Study,
    Trial,
)
from espnet3.bin.atlas.core.reports import sync_trials_csv
from espnet3.bin.atlas.core.utils import get_utc_now, parse_utc, read_csv, write_csv


def check_mode(mode) -> str:
    """Return ``mode`` if it is ``min`` or ``max``, else raise ``ValueError``."""
    if mode not in ("min", "max"):
        raise ValueError(f"metric.mode must be 'min' or 'max', got {mode!r}")
    return mode


def is_better(score, other, mode: str) -> bool:
    """Return whether ``score`` beats ``other`` under ``mode``."""
    score, other = float(score), float(other)
    return score < other if check_mode(mode) == "min" else score > other


def _matches(**expected) -> Callable[[dict], bool]:
    """Return a row predicate requiring every ``column == value`` of ``expected``."""

    def predicate(row: dict) -> bool:
        return all(row.get(column) == value for column, value in expected.items())

    return predicate


def _trial_score(trial: Trial) -> float:
    """Return a trial's score as a float, for choosing the best trial."""
    return float(trial.score)


def _trial_order(row: dict) -> tuple:
    """Sort key for trial rows: creation time, then id."""
    return row["created_at"], row["trial_id"]


def _finish_order(row: dict) -> tuple:
    """Sort key for node runs: finish time, then id."""
    return row.get("finished_at") or "", row["run_id"]


def _event_order(row: dict) -> int:
    """Sort key for event rows: their sequence id."""
    return int(row.get("id") or 0)


class StateStore:
    """Persist study state in one CSV file per table under the study directory."""

    #: Each table's primary-key column, used by every row lookup and update.
    table_keys = {
        "studies": "study_id",
        "trials": "trial_id",
        "node_runs": "run_id",
        "jobs": "job_id",
        "events": "id",
    }
    #: Trial fields stored as JSON text in their own CSV column.
    trial_json_columns = {
        "config_patch": "config_patch_json",
        "metrics": "metrics_json",
        "extra_stages": "extra_stages_json",
    }

    def __init__(self, path: Path):
        """Open (or create) the state store of the study directory ``path``."""
        self.study_dir = Path(path)
        self.study_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.study_dir / ".state.lock"

    # ------------------------------------------------------------ table I/O
    def _read_unlocked(self, table: str) -> list[dict]:
        """Read and JSON-decode every row of ``table`` without locking."""
        rows = []
        for row in read_csv(self.study_dir / f"state_{table}.csv"):
            rows.append(
                {key: json.loads(value) for key, value in row.items() if value != ""}
            )
        return rows

    def _write_unlocked(self, table: str, rows: list[dict]) -> None:
        """Atomically overwrite ``table`` with JSON-encoded ``rows``."""
        columns = sorted({key for row in rows for key in row})
        encoded = [
            {key: json.dumps(value, ensure_ascii=False) for key, value in row.items()}
            for row in rows
        ]
        write_csv(self.study_dir / f"state_{table}.csv", columns, encoded)

    def _rows(
        self, table: str, where: Callable[[dict], bool] | None = None
    ) -> list[dict]:
        """Return the rows of ``table`` matching ``where`` (all rows if ``None``)."""
        with FileLock(self.lock_path):
            rows = self._read_unlocked(table)
        if where is None:
            return rows
        return [row for row in rows if where(row)]

    def _row(self, table: str, key: str) -> dict | None:
        """Return the row of ``table`` with primary key ``key``, or ``None``."""
        rows = self._rows(table, _matches(**{self.table_keys[table]: key}))
        return rows[0] if rows else None

    def _upsert(self, table: str, value: dict) -> None:
        """Replace (or add) the row of ``table`` sharing ``value``'s primary key."""
        key = self.table_keys[table]
        with FileLock(self.lock_path):
            rows = [row for row in self._read_unlocked(table) if row[key] != value[key]]
            self._write_unlocked(table, [*rows, dict(value)])

    def _update(self, table, key, changes, only_if: Callable | None = None) -> bool:
        """Merge ``changes`` (a dict, or ``row -> dict``) into one row."""
        with FileLock(self.lock_path):
            rows = self._read_unlocked(table)
            for row in rows:
                if row[self.table_keys[table]] != key:
                    continue
                if only_if is not None and not only_if(row):
                    continue
                row.update(changes(row) if callable(changes) else changes)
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
        """Return the study record; ``StopIteration`` if it does not exist."""
        return Study(**next(iter(self._rows("studies", _matches(study_id=study_id)))))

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
    @classmethod
    def _row_to_trial(cls, row: dict) -> Trial:
        """Decode a ``trials`` CSV row into a ``Trial``."""
        json_columns = set(cls.trial_json_columns.values())
        values = {key: value for key, value in row.items() if key not in json_columns}
        for name, column in cls.trial_json_columns.items():
            values[name] = json.loads(row.get(column) or "null")
        field_names = {field.name for field in fields(Trial)}
        values = {
            key: value
            for key, value in values.items()
            if key in field_names and value is not None
        }
        if values.get("resolved_config_path"):
            values["resolved_config_path"] = Path(values["resolved_config_path"])
        return Trial(**values)

    @classmethod
    def _trial_to_row(cls, trial: Trial) -> dict:
        """Encode a ``Trial`` as a ``trials`` CSV row."""
        row = asdict(trial)
        if trial.resolved_config_path:
            row["resolved_config_path"] = str(trial.resolved_config_path)
        for name, column in cls.trial_json_columns.items():
            row[column] = json.dumps(row.pop(name), ensure_ascii=False)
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
        """Return one trial; ``StopIteration`` if it does not exist."""
        return self._row_to_trial(
            next(iter(self._rows("trials", _matches(trial_id=trial_id))))
        )

    def list_trials(self, study_id: str, status: str | None = None) -> list[Trial]:
        """List the study's trials (optionally of one status) in creation order."""
        expected = {"study_id": study_id}
        if status is not None:
            expected["status"] = status
        rows = sorted(self._rows("trials", _matches(**expected)), key=_trial_order)
        return [self._row_to_trial(row) for row in rows]

    def get_best_trial(self, study_id, metric, mode, exclude_trial_id=None):
        """Return the trial with the lowest (``min``) or highest (``max``) score."""
        pick = max if check_mode(mode) == "max" else min
        scored = [
            trial
            for trial in self.list_trials(study_id)
            if trial.score is not None
            and trial.score_name == metric
            and trial.trial_id != exclude_trial_id
        ]
        return pick(scored, key=_trial_score) if scored else None

    # ------------------------------------------------------------ node runs
    def create_node_run(self, run_id, study_id, node_name, trial_id=None, attempt=0):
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
            only_if=_matches(status="pending"),
        )

    def begin_node_run(self, run_id: str, pid: int | None = None) -> None:
        """Mark a node run ``running`` and record its start time and local pid."""
        self._update_node_run(
            run_id, status="running", started_at=get_utc_now(), local_pid=pid
        )

    def finish_node_run(self, run_id: str, result: StageResult) -> bool:
        """Finish an open node run with ``result``; ``False`` if already finished."""
        failed = result.status in {"failure", "timeout", "retry"}

        def is_open(row: dict) -> bool:
            return row["status"] in OPEN_RUN_STATUSES

        return self._update(
            "node_runs",
            run_id,
            {
                "status": "failed" if failed else "completed",
                "finished_at": get_utc_now(),
                "result_status": result.status,
                "result_payload_json": result.to_json(),
            },
            only_if=is_open,
        )

    def get_pending_node_runs(self, study_id: str) -> list[dict]:
        """List the study's ``pending`` node runs ordered by run id."""
        rows = self._rows("node_runs", _matches(study_id=study_id, status="pending"))
        return sorted(rows, key=itemgetter("run_id"))

    def get_node_run(self, run_id: str) -> dict | None:
        """Return one node run row, or ``None``."""
        return self._row("node_runs", run_id)

    def list_node_runs(self, study_id: str) -> list[dict]:
        """List all of the study's node runs ordered by run id."""
        rows = self._rows("node_runs", _matches(study_id=study_id))
        return sorted(rows, key=itemgetter("run_id"))

    def last_node_result(self, study_id, node_name, trial_id) -> StageResult | None:
        """Return the latest finished result of ``node_name`` for ``trial_id``."""
        runs = [
            run
            for run in self.list_node_runs(study_id)
            if run["node_name"] == node_name
            and run["trial_id"] == trial_id
            and run.get("result_payload_json")
        ]
        if not runs:
            return None
        latest = max(runs, key=_finish_order)
        return StageResult.from_json(latest["result_payload_json"])

    # ----------------------------------------------------------------- jobs
    @staticmethod
    def _row_to_job(row: dict) -> JobRecord:
        """Decode a ``jobs`` CSV row into a ``JobRecord``."""
        return JobRecord(**{key: value for key, value in row.items() if key != "id"})

    def create_job(self, job: JobRecord) -> None:
        """Persist a new job record."""
        self._upsert("jobs", asdict(job))

    def update_job_status(self, job_id, status, external_id=None, backend=None):
        """Update a job's status and, once known, its backend and external id."""

        def changes(row: dict) -> dict:
            if row.get("status") in TERMINAL_JOB_STATUSES and (
                status not in TERMINAL_JOB_STATUSES
            ):  # a terminal status is final; only fill in missing identifiers
                return {
                    "external_id": row.get("external_id") or external_id,
                    "backend": row.get("backend") or backend,
                }
            new = {
                "status": status,
                "external_id": external_id or row.get("external_id"),
                "updated_at": get_utc_now(),
            }
            if backend is not None:
                new["backend"] = backend
            return new

        self._update("jobs", job_id, changes)

    def list_jobs(self, study_id: str, job_type: str | None = None) -> list[JobRecord]:
        """List the study's jobs (optionally of one type) in creation order."""
        expected = {"study_id": study_id}
        if job_type is not None:
            expected["job_type"] = job_type
        rows = sorted(
            self._rows("jobs", _matches(**expected)), key=itemgetter("created_at")
        )
        return [self._row_to_job(row) for row in rows]

    def list_active_jobs(self, study_id: str) -> list[JobRecord]:
        """List the study's jobs that are not in a terminal status."""
        return [
            job for job in self.list_jobs(study_id) if job.status in ACTIVE_JOB_STATUSES
        ]

    def find_job_by_node_run(self, node_run_id: str) -> JobRecord | None:
        """Return the most recently created job of a node run, if any."""
        rows = self._rows("jobs", _matches(node_run_id=node_run_id))
        if not rows:
            return None

        def creation_order(indexed_row) -> tuple:
            index, row = indexed_row
            return row["created_at"], index  # later insertion wins a timestamp tie

        _, latest = max(enumerate(rows), key=creation_order)
        return self._row_to_job(latest)

    def compute_trial_gpu_hours(self, study_id: str) -> float:
        """Sum GPU-hours of the study's trial node runs (elapsed hours x GPUs)."""
        gpus_by_run: dict[str, tuple[str, int]] = {}
        for job in self._rows("jobs", _matches(study_id=study_id)):
            if not job.get("node_run_id"):
                continue
            try:
                resources = json.loads(job.get("resources_json") or "{}") or {}
            except json.JSONDecodeError:
                resources = {}
            gpus = max(0, int(resources.get("gpus") or 1))
            nodes = max(1, int(resources.get("nodes") or 1))
            created = str(job.get("created_at") or "")
            run_id = str(job["node_run_id"])
            if run_id not in gpus_by_run or created >= gpus_by_run[run_id][0]:
                gpus_by_run[run_id] = (created, gpus * nodes)
        now = datetime.now(timezone.utc)
        total = 0.0
        for run in self._rows("node_runs", _matches(study_id=study_id)):
            if run.get("trial_id") is None or not run.get("started_at"):
                continue
            end = parse_utc(run["finished_at"]) if run.get("finished_at") else now
            hours = max(
                0.0, (end - parse_utc(run["started_at"])).total_seconds() / 3600
            )
            total += hours * gpus_by_run.get(str(run["run_id"]), ("", 1))[1]
        return total

    # --------------------------------------------------------------- events
    def list_events(self, study_id: str) -> list[dict]:
        """List the study's events ordered by id."""
        return sorted(
            self._rows("events", _matches(study_id=study_id)), key=_event_order
        )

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
