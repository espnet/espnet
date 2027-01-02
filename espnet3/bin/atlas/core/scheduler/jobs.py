"""Submitted jobs: reserve, submit through the agent, query and reconcile them."""

from __future__ import annotations

import json
import os
import shlex
import sys
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock

from espnet3.bin.atlas.core import SubmissionCancelledError, SubmissionFailedError
from espnet3.bin.atlas.core.models import (
    JOB_STATUSES,
    OPEN_RUN_STATUSES,
    TERMINAL_JOB_STATUSES,
    AgentRequest,
    JobRecord,
    Resources,
    StageResult,
)
from espnet3.bin.atlas.core.utils import get_utc_now, save_yaml
from espnet3.bin.atlas.resources import load_prompt, load_schema

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.scheduler.runtime import AtlasGraphRuntime


def worker_env() -> dict[str, str]:
    """Return the environment of a submitted worker: this checkout on PYTHONPATH."""
    root = str(Path(__file__).resolve().parents[5])
    extra = os.environ.get("PYTHONPATH", "")
    return {"PYTHONPATH": os.pathsep.join(path for path in (root, extra) if path)}


def external_job_result(status: str) -> StageResult:
    """Translate a backend job's terminal status into a stage result."""
    if status == "completed":
        return StageResult(status="success", message="External job completed")
    if status == "timeout":
        return StageResult(status="timeout", message="External job timed out")
    return StageResult(status="failure", message=f"External job ended with {status}")


def in_refresh_scope(job: JobRecord, trial_id, include_trial_jobs: bool) -> bool:
    """Whether a non-tick job belongs to a (possibly per-trial) refresh."""
    if job.job_type == "tick":
        return False
    if trial_id is not None and job.trial_id != trial_id:
        return False
    return include_trial_jobs or job.job_type != "trial"


class JobManager:
    """Submit node runs as jobs through the agent and keep their records current."""

    def __init__(self, runtime: "AtlasGraphRuntime") -> None:
        """Bind to the runtime whose state, graph and agent are used."""
        self.runtime = runtime

    def active_trial_jobs(self) -> list[JobRecord]:
        """Return the study's active ``trial`` jobs."""
        runtime = self.runtime
        active_jobs = runtime.state.list_active_jobs(runtime.study_id)
        return [job for job in active_jobs if job.job_type == "trial"]

    def build_job_name(self, node_name: str, trial_id: str | None = None) -> str:
        """Build a short backend-friendly job name from the study, trial and node."""
        study = self.runtime.study_dir.name.replace("_", "-")
        if not trial_id:
            return f"atlas-{study}-{node_name.replace('_', '-')}"[:200]
        suffix = trial_id.split("_", 1)[1] if trial_id.startswith("trial_") else ""
        trial = f"trial-{int(suffix):04d}" if suffix.isdigit() else trial_id
        return f"atlas-{study}-{trial.replace('_', '-')}"[:200]

    def build_node_worker_command(
        self, node_name, run_id, trial_id, attempt_id
    ) -> list[str]:
        """Build the ``espnet3.bin.atlas.worker`` argv for a submitted node run."""
        command = [sys.executable, "-m", "espnet3.bin.atlas.worker"]
        command += ["--study-dir", str(self.runtime.study_dir)]
        command += ["--recipe-dir", str(self.runtime.recipe_dir)]
        command += ["--node", node_name, "--run-id", run_id, "--attempt-id", attempt_id]
        if trial_id:
            command += ["--trial-id", trial_id]
        return command

    # ---------------------------------------------------------- reconciling
    def refresh_active(self, trial_id=None, include_trial_jobs=True) -> None:
        """Replay unreconciled terminal jobs, then query the agent for active ones."""
        state = self.runtime.state
        for job in state.list_jobs(self.runtime.study_id):
            if not in_refresh_scope(job, trial_id, include_trial_jobs):
                continue
            if job.status not in TERMINAL_JOB_STATUSES or not job.node_run_id:
                continue
            if job.status == "cancelled" and job.external_id is None:
                continue  # never launched; its node run stays pending for resume
            node_run = state.get_node_run(job.node_run_id)
            if node_run and node_run["status"] in OPEN_RUN_STATUSES:
                self.reconcile_terminal(job, job.status)
        active = [
            job
            for job in state.list_active_jobs(self.runtime.study_id)
            if in_refresh_scope(job, trial_id, include_trial_jobs)
        ]
        self.reconcile(active)

    def reconcile_ticks(self, exclude_job_id: str | None = None) -> None:
        """Correct the recorded status of tick jobs that died (via the agent)."""
        ticks = [
            job
            for job in self.runtime.state.list_active_jobs(self.runtime.study_id)
            if job.job_type == "tick"
            and job.job_id != exclude_job_id
            and job.external_id
        ]
        self.reconcile(ticks, tick=True)

    def reconcile(self, jobs: list[JobRecord], tick: bool = False) -> None:
        """Ask the agent for ``jobs``' statuses and apply what changed."""
        statuses = self.query_statuses(jobs) if jobs else None
        if not statuses:
            return
        for job in jobs:
            status = statuses[job.job_id]
            if tick and status in {"unknown", job.status}:
                continue
            self.runtime.state.update_job_status(
                job.job_id, status, external_id=job.external_id
            )
            if tick:
                self.runtime.event(
                    "tick_job_state_reconciled",
                    job_id=job.job_id,
                    external_id=job.external_id,
                    previous_status=job.status,
                    status=status,
                    source="agent",
                )
            elif status in TERMINAL_JOB_STATUSES:
                self.reconcile_terminal(job, status)

    def query_statuses(self, jobs) -> dict[str, str] | None:
        """Ask the agent for each job's status; ``None`` if the call fails."""
        payload = []
        for job in jobs:
            command = json.loads(job.command_json)
            payload.append(
                {
                    "job_id": job.job_id,
                    "backend": job.backend,
                    "external_id": job.external_id,
                    "status": job.status,
                    "job_type": job.job_type,
                    "command": command.get("command", []),
                    "metadata": command.get("metadata", {}),
                    "resources": json.loads(job.resources_json or "{}"),
                    "workdir": job.workdir,
                    "stdout": job.stdout_path,
                    "stderr": job.stderr_path,
                }
            )
        try:
            result = self.run_submission_action("status", {"jobs": payload})
        except Exception as exc:
            self.runtime.logger.warning("Job status agent failed: %s", exc)
            return None
        reported = {
            str(item.get("job_id")): str(item.get("status", "unknown"))
            for item in result.get("jobs", [])
            if isinstance(item, dict)
        }
        statuses = {}
        for job in jobs:
            status = reported.get(job.job_id)
            statuses[job.job_id] = status if status in JOB_STATUSES else "unknown"
        return statuses

    def reconcile_terminal(self, job: JobRecord, status: str) -> None:
        """Finish a job's open node run from its terminal status and route onward."""
        if not job.node_run_id:
            return
        state = self.runtime.state
        node_run = state.get_node_run(job.node_run_id)
        if not node_run or node_run["status"] not in OPEN_RUN_STATUSES:
            return
        result = external_job_result(status)
        if job.trial_id:
            trial = state.get_trial(job.trial_id)
            if trial.status == "early_stopped":  # the early-stop decision wins
                result = StageResult(
                    status="early_stopped",
                    message="Trial early stopped by the agent",
                    payload={"trial_id": job.trial_id},
                )
            elif status != "completed":
                trial.status = "timeout" if status == "timeout" else "failed"
                state.update_trial(trial)
        if not state.finish_node_run(job.node_run_id, result):
            return  # another tick finished this run first; do not route twice
        self.runtime.event(
            "node_finished",
            run_id=job.node_run_id,
            node_name=node_run["node_name"],
            trial_id=node_run["trial_id"],
            status=result.status,
            message=result.message,
        )
        self.runtime.schedule_next(
            node_run["node_name"], result, node_run["trial_id"], controller_mode=True
        )

    # ----------------------------------------------------------- submitting
    def run_submission_action(self, operation: str, context: dict) -> dict:
        """Ask the coding agent to ``submit`` or report the ``status`` of jobs."""
        runtime = self.runtime
        submission = runtime.config.atlas.submission
        instructions = str(submission.instructions or "")
        prompt = load_prompt("job_operate", instructions=instructions or "(none)")
        request_context = {
            "operation": operation,
            "instructions": instructions,
            "budget": runtime.budget.context(),
            **context,
            "agent_task_instructions": prompt,
        }
        request = AgentRequest(
            task=f"job_{operation}",
            objective=prompt,
            context_files={
                "submission_request": json.dumps(
                    request_context, ensure_ascii=False, indent=2, default=str
                )
            },
            allowed_actions=[
                "inspect the supplied study and job context",
                "submit or query only the supplied job(s)",
            ],
            output_schema=load_schema(f"job_{operation}"),
        )
        artifact_dir = (
            runtime.study_dir
            / "agent"
            / "submission"
            / f"{operation}_{uuid.uuid4().hex}"
        )
        response = runtime.agent.run(request, artifact_dir=artifact_dir)
        if response.status != "success":
            raise SubmissionFailedError(
                f"Job {operation} agent failed: {response.message}: {response.content}"
            )
        if not response.structured:
            raise SubmissionFailedError(
                f"Job {operation} agent returned invalid JSON: {response.content}"
            )
        return response.structured

    def submit(
        self,
        *,
        job_id: str,
        job_type: str,
        name: str,
        command: list[str],
        workdir: Path,
        stdout: Path,
        stderr: Path,
        resources: Resources,
        env: dict[str, str] | None = None,
        metadata: dict | None = None,
        trial_id: str | None = None,
        node_run_id: str | None = None,
    ) -> JobRecord:
        """Submit a job through the agent; a ``submitting`` record is reserved first."""
        state = self.runtime.state
        job_metadata = {**(metadata or {}), "environment": env or {}, "name": name}
        job = JobRecord(
            job_id=job_id,
            study_id=self.runtime.study_id,
            status="submitting",
            job_type=job_type,
            trial_id=trial_id,
            node_run_id=node_run_id,
            command_json=json.dumps(
                {"command": command, "metadata": job_metadata},
                ensure_ascii=False,
                default=str,
            ),
            resources_json=json.dumps(asdict(resources), ensure_ascii=False),
            workdir=str(workdir),
            stdout_path=str(stdout),
            stderr_path=str(stderr),
        )
        state.create_job(job)
        context = {
            "job": {
                "job_id": job_id,
                "job_type": job_type,
                "name": name,
                "command": command,
                "workdir": str(workdir),
                "stdout": str(stdout),
                "stderr": str(stderr),
                "script_path": str(stdout.with_name("job.sh")),
                "environment": env or {},
                "resource_limits": asdict(resources),
                "metadata": job_metadata,
            }
        }
        try:
            result = self.run_submission_action("submit", context)
        except SubmissionCancelledError:
            state.update_job_status(job_id, "cancelled")
            raise
        if result.get("status") != "submitted" or not result.get("external_id"):
            state.update_job_status(job_id, "failed")
            raise SubmissionFailedError(
                f"Job submission failed: {result.get('message', result)}"
            )
        backend = str(result.get("backend") or "custom")
        external_id = str(result["external_id"])
        state.update_job_status(
            job_id, "submitted", external_id=external_id, backend=backend
        )
        return replace(
            job,
            backend=backend,
            external_id=external_id,
            status="submitted",
            updated_at=get_utc_now(),
        )

    def launch(
        self,
        *,
        job_id: str,
        job_type: str,
        node_name: str,
        command: list[str],
        output_dir: Path,
        resources: Resources,
        trial_id: str | None = None,
        node_run_id: str | None = None,
        metadata: dict | None = None,
    ) -> JobRecord:
        """Submit one worker job; record the outcome beside its logs and as an event."""
        runtime = self.runtime
        output_dir.mkdir(parents=True, exist_ok=True)
        job_metadata = {
            **(metadata or {}),
            "job_id": job_id,
            "job_type": job_type,
            "command": command,
            "resources": asdict(resources),
            "workdir": str(runtime.recipe_dir),
        }
        try:
            job = self.submit(
                job_id=job_id,
                job_type=job_type,
                name=self.build_job_name(node_name, trial_id),
                command=command,
                workdir=runtime.recipe_dir,
                stdout=output_dir / "stdout.log",
                stderr=output_dir / "stderr.log",
                resources=resources,
                env=worker_env(),
                metadata=job_metadata,
                trial_id=trial_id,
                node_run_id=node_run_id,
            )
        except SubmissionCancelledError:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            (output_dir / "submission_error.txt").write_text(
                error + "\n", encoding="utf-8"
            )
            runtime.event(
                "job_submission_failed",
                job_id=job_id,
                job_type=job_type,
                node_name=node_name,
                trial_id=trial_id,
                error=error,
            )
            raise
        save_yaml(
            output_dir / "submission.yaml",
            {**job_metadata, "backend": job.backend, "external_id": job.external_id},
        )
        runtime.event(
            "job_submitted",
            job_id=job_id,
            job_type=job_type,
            run_id=node_run_id,
            node_name=node_name,
            trial_id=trial_id,
            backend=job.backend,
            external_id=job.external_id,
            command=" ".join(shlex.quote(part) for part in command),
        )
        return job

    def submit_pending_trial_nodes(self) -> None:
        """Submit pending ``execution: submission`` node runs under the submit lock."""
        if self.runtime.stop_requested():
            return
        with FileLock(self.runtime.study_dir / ".lock_trial_submit"):
            try:
                self._submit_pending_trial_nodes_locked()
            except SubmissionCancelledError:
                return

    def _submit_pending_trial_nodes_locked(self) -> None:
        """Submit pending submission nodes in order while parallel slots remain."""
        runtime = self.runtime
        active = len(self.active_trial_jobs())
        for node_run in runtime.state.get_pending_node_runs(runtime.study_id):
            node_config = runtime.graph.nodes[node_run["node_name"]]
            if node_config.execution == "local":
                continue
            if active >= runtime.budget.limit("max_parallel_trials"):
                return
            existing = runtime.state.find_job_by_node_run(node_run["run_id"])
            if existing is not None and not (
                existing.status == "cancelled" and existing.external_id is None
            ):
                continue
            trial_id, run_id = node_run["trial_id"], node_run["run_id"]
            if trial_id and self._attempts_exhausted(node_run):
                continue
            attempt_id = f"attempt_{int(node_run['attempt'] or 0):06d}"
            marker_dir = runtime.files.node_runs / run_id
            output_dir = marker_dir
            if trial_id:
                output_dir = runtime.files.trial(trial_id).attempt(attempt_id)
            command = self.build_node_worker_command(
                node_run["node_name"], run_id, trial_id, attempt_id
            )
            self.launch(
                job_id=f"job_{uuid.uuid4().hex}",
                job_type="trial",
                node_name=node_run["node_name"],
                command=command,
                output_dir=output_dir,
                resources=runtime.trial_resources,
                trial_id=trial_id,
                node_run_id=run_id,
                metadata={"marker_dir": str(marker_dir)},
            )
            if trial_id:
                self._count_attempt(trial_id)
            active += 1

    def _count_attempt(self, trial_id: str) -> None:
        """One submission of a trial job is one attempt, whether or not it starts."""
        trial = self.runtime.state.get_trial(trial_id)
        trial.attempt_count += 1
        self.runtime.state.update_trial(trial)

    def _attempts_exhausted(self, node_run: dict) -> bool:
        """Fail a trial-run node at ``trial.max_attempts`` instead of submitting it.

        The trial's chain ends here: routing the failure through the graph would
        only queue the same node again.
        """
        runtime = self.runtime
        if runtime.graph.role_of(node_run["node_name"]) != "trial_run":
            return False
        limit = int(runtime.config.atlas.trial.max_attempts)
        trial = runtime.state.get_trial(node_run["trial_id"])
        if limit <= 0 or trial.attempt_count < limit:
            return False
        trial.status = "failed"
        runtime.state.update_trial(trial)
        result = StageResult(
            status="failure",
            message=f"{trial.trial_id} reached trial.max_attempts={limit}",
            payload={"trial_id": trial.trial_id, "attempts_exhausted": True},
        )
        if runtime.state.claim_pending_node_run(node_run["run_id"]):
            runtime.state.finish_node_run(node_run["run_id"], result)
            runtime.event(
                "node_finished",
                run_id=node_run["run_id"],
                node_name=node_run["node_name"],
                trial_id=trial.trial_id,
                status=result.status,
                message=result.message,
            )
        return True
