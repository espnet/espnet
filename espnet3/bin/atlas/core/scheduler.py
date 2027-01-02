"""Graph runtime and scheduler: runs nodes, submits jobs, tracks the budget."""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

import yaml
from filelock import FileLock

from espnet3.bin.atlas.agents.session import StudySessionAgentClient
from espnet3.bin.atlas.core import (
    AtlasError,
    InvalidAgentResponseError,
    SubmissionCancelledError,
)
from espnet3.bin.atlas.core.graph import Resources, load_stage_class
from espnet3.bin.atlas.core.models import AgentRequest, StageContext, StageResult
from espnet3.bin.atlas.core.state import (
    _ACTIVE_JOB_STATUSES,
    _OPEN_RUN_STATUSES,
    _TERMINAL_JOB_STATUSES,
    JobRecord,
)
from espnet3.bin.atlas.core.utils import (
    convert_pairs_to_dict,
    get_utc_now,
    read_csv,
    write_text_atomically,
)
from espnet3.bin.atlas.resources import load_prompt, load_schema

_FAILED_TRIAL_STATUSES = frozenset({"failed", "timeout", "cancelled"})
_JOB_STATUSES = _ACTIVE_JOB_STATUSES | _TERMINAL_JOB_STATUSES
_BUDGET_KEYS = (
    "max_trials",
    "max_parallel_trials",
    "max_failures",
    "no_improve_stop",
    "max_wallclock_hours",
    "max_gpu_hours",
)
_PROGRESS_COLUMNS = {
    "epoch": ("epoch", "Epoch"),
    "iteration": ("step", "global_step", "Step", "GlobalStep"),
}
_KEYPOINT_LABELS = {
    "epoch": "epoch {target}/{total_epochs}",
    "iteration": "iteration {target}",
    "elapsed_time": "elapsed GPU runtime {target}s",
}


def _worker_env() -> dict[str, str]:
    """Return the environment of a submitted worker: this checkout on PYTHONPATH."""
    root = str(Path(__file__).resolve().parents[4])
    extra = os.environ.get("PYTHONPATH", "")
    return {"PYTHONPATH": os.pathsep.join(p for p in (root, extra) if p)}


def _utc(text: str) -> datetime:
    """Parse an ISO timestamp as an aware UTC datetime."""
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _hours_since(text: str) -> float:
    """Return the hours elapsed since the ISO timestamp ``text``."""
    return max(0.0, (datetime.now(timezone.utc) - _utc(text)).total_seconds() / 3600)


class _SkillAgent:
    """Agent wrapper that attaches a skill's ``SKILL.md`` to every request."""

    def __init__(self, agent, skill_path: Traversable):
        """Wrap ``agent`` so each request carries ``skill_path``'s instructions."""
        self.agent = agent
        self.skill_path = skill_path

    def run(self, request, artifact_dir=None):
        """Inject the skill instructions and delegate to the wrapped agent."""
        context_files = {**(request.context_files or {})}
        context_files["skill_instructions"] = self.skill_path.read_text(
            encoding="utf-8"
        )
        return self.agent.run(
            replace(request, context_files=context_files), artifact_dir=artifact_dir
        )


def _find_skill_path(recipe_dir: Path, skill: str) -> Traversable:
    """Return ``skill``'s ``SKILL.md``: recipe-local override, else packaged."""
    if not skill or any(part in skill for part in ("/", "\\", "..")):
        raise ValueError(f"Invalid skill name: {skill!r}")
    for root in (recipe_dir, *recipe_dir.parents):
        path = root / ".agents" / "skills" / skill / "SKILL.md"
        if path.is_file():
            return path
    builtin = files("espnet3.bin.atlas.resources").joinpath("skills", skill, "SKILL.md")
    if builtin.is_file():
        return builtin
    raise FileNotFoundError(
        f"Skill '{skill}' not found under .agents/skills from {recipe_dir} "
        "or in packaged ATLAS skills"
    )


def _external_job_result(status: str) -> StageResult:
    """Translate a backend job's terminal status into a stage result."""
    if status == "completed":
        return StageResult(status="success", message="External job completed")
    if status == "timeout":
        return StageResult(status="timeout", message="External job timed out")
    return StageResult(status="failure", message=f"External job ended with {status}")


def _latest_progress(metrics_csv: Path, columns: tuple[str, ...]) -> int | None:
    """Return the last populated integer of any of ``columns`` in a Lightning CSV."""
    try:
        # Lightning emits rows with only train or only validation fields.
        for row in reversed(read_csv(metrics_csv)):
            for col in columns:
                if row.get(col) not in ("", None):
                    return int(float(row[col]))
    except Exception:
        pass
    return None


def _terminate(proc) -> None:
    """Terminate ``proc``, killing it if it ignores the request."""
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_supervised(commands, cwd, timeout=None, on_poll=None, interval=0.0):
    """Run ``(group, log, argv)`` commands in order under a timeout and a poll hook.

    ``on_poll(is_running)`` is called every ``interval`` seconds; returning
    ``True`` stops the current command. Returns ``(outcome, group, returncode)``
    with outcome ``completed``, ``failure``, ``timeout`` or ``early_stopped``.
    """
    group = None
    for group, log_path, argv in commands:
        started = time.monotonic()
        next_check = started + interval
        with open(log_path, "a", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                env=os.environ.copy(),
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            while proc.poll() is None:
                now = time.monotonic()
                if timeout is not None and now - started >= timeout:
                    _terminate(proc)
                    return "timeout", group, None
                if on_poll is not None and now >= next_check:
                    if on_poll(lambda: proc.poll() is None) and proc.poll() is None:
                        _terminate(proc)
                        return "early_stopped", group, None
                    next_check = time.monotonic() + interval
                time.sleep(
                    min(5.0, max(0.1, next_check - time.monotonic()))
                    if on_poll
                    else 0.5
                )
        if proc.returncode != 0:
            return "failure", group, proc.returncode
    return "completed", group, 0


class AtlasGraphRuntime:
    """Drive one study's graph: run local nodes, submit jobs, reconcile, budget."""

    def __init__(
        self,
        study_dir,
        recipe_dir,
        config,
        graph,
        state,
        trial_resources_default,
        agent,
    ):
        """Build the runtime from a loaded config, graph, state store and agent."""
        self.study_dir = Path(study_dir).resolve()
        self.recipe_dir = Path(recipe_dir).resolve()
        self.config = config
        self.graph = graph
        self.state = state
        self.trial_resources_default = trial_resources_default
        self.study_id = str(config.atlas.study_name)
        self.agent = StudySessionAgentClient(
            agent,
            state,
            self.study_id,
            self.study_dir,
            self.recipe_dir,
            configured_session_id=getattr(config.atlas.agent, "session_id", None),
        )
        self.logger = logging.getLogger("espnet3.bin.atlas")
        self._validate_early_stopping_config()

    # ------------------------------------------------------------- helpers
    def _budget(self, key: str, default=0) -> int:
        """Return an integer budget setting, treating null/missing as ``default``."""
        return int(getattr(self.config.atlas.budget, key, default) or default)

    def _event(self, event_type: str, **payload) -> None:
        """Append one event for this study."""
        self.state.append_event(self.study_id, event_type, payload)

    def _active_trial_jobs(self) -> list[JobRecord]:
        """Return the study's active ``trial`` jobs."""
        return [
            j
            for j in self.state.list_active_jobs(self.study_id)
            if j.job_type == "trial"
        ]

    def _stop_requested(self) -> bool:
        """Return whether the study's ``STOP`` file exists."""
        return (self.study_dir / "STOP").exists()

    def _new_node_run(self, node_name: str, trial_id=None, attempt=0, **extra) -> str:
        """Create a pending node run, record the event, and return its run id."""
        run_id = f"run_{uuid.uuid4().hex}"
        self.state.create_node_run(run_id, self.study_id, node_name, trial_id, attempt)
        self._event(
            "node_scheduled",
            run_id=run_id,
            node_name=node_name,
            trial_id=trial_id,
            **extra,
        )
        return run_id

    def _early_stop_intervals(self, total_epochs: int = 0) -> dict[str, int]:
        """Return the early-stopping intervals; a null epoch interval means a tenth."""
        cfg = getattr(self.config.atlas, "early_stopping", None)
        epoch = getattr(cfg, "epoch_interval", None)
        if epoch is None:
            epoch = max(1, round(total_epochs / 10)) if total_epochs > 0 else 0
        return {
            "epoch": max(0, int(epoch or 0)),
            "iteration": max(0, int(getattr(cfg, "iteration_interval", 0) or 0)),
            "elapsed_time": max(
                0, int(getattr(cfg, "elapsed_time_interval_sec", 0) or 0)
            ),
        }

    def _validate_early_stopping_config(self) -> None:
        """Require early stopping to use at most one progress clock."""
        if getattr(self.config.atlas, "early_stopping", None) is None:
            return
        try:
            intervals = self._early_stop_intervals(total_epochs=10)
        except (TypeError, ValueError) as exc:
            raise AtlasError(
                "early_stopping intervals must be null or integer seconds/iterations."
            ) from exc
        enabled = [name for name, value in intervals.items() if value > 0]
        if len(enabled) > 1:
            raise AtlasError(
                "early_stopping accepts only one trigger, but multiple are enabled: "
                f"{', '.join(enabled)}. Set unused intervals to 0. "
                "In particular, set epoch_interval: 0 when using iteration_interval "
                "or elapsed_time_interval_sec."
            )

    def get_gpu_monitor_interval_sec(self) -> int:
        """Return the GPU job poll interval, ``tick_interval_sec_trial_active``."""
        configured = getattr(self.config.atlas, "tick_interval_sec_trial_active", 600)
        return max(1, int(configured or 600))

    def get_bootstrap_node_name(self) -> str:
        """Return the first node: ``propose_trial`` once a knowledge pack exists."""
        knowledge_pack = self.study_dir / "knowledge" / "knowledge_pack.md"
        if knowledge_pack.is_file() and "propose_trial" in self.graph.nodes:
            return "propose_trial"
        return self.graph.start

    def _build_job_name(self, node_name: str, trial_id: str | None) -> str:
        """Build a short backend-friendly job name from the study, trial and node."""
        study = self.study_dir.name.replace("_", "-")
        if not trial_id:
            return f"ar-{study}-{node_name.replace('_', '-')}"[:200]
        suffix = trial_id.split("_", 1)[1] if trial_id.startswith("trial_") else ""
        trial = f"trial-{int(suffix):04d}" if suffix.isdigit() else trial_id
        return f"ar-{study}-{trial.replace('_', '-')}"[:200]

    def _build_node_worker_command(
        self, node_name, run_id, trial_id, attempt_id
    ) -> list[str]:
        """Build the ``espnet3.bin.atlas.worker`` argv for a submitted node run."""
        command = [sys.executable, "-m", "espnet3.bin.atlas.worker"]
        command += [
            "--study-dir",
            str(self.study_dir),
            "--recipe-dir",
            str(self.recipe_dir),
        ]
        command += ["--node", node_name, "--run-id", run_id, "--attempt-id", attempt_id]
        if trial_id:
            command += ["--trial-id", trial_id]
        return command

    # --------------------------------------------------------- node running
    def run_node(
        self,
        node_name,
        run_id,
        trial_id=None,
        attempt_id=None,
        controller_mode=False,
        gpu_self_controller=False,
    ):
        """Execute one node's stage and, unless it ended the graph, route onward."""
        result, done = self._execute_node_stage(
            node_name, run_id, trial_id, attempt_id, gpu_self_controller
        )
        if not done:
            self._schedule_next(node_name, result, trial_id, controller_mode)
        return result

    def _execute_node_stage(
        self, node_name, run_id, trial_id, attempt_id, gpu_self_controller=False
    ):
        """Run one node's stage and record its events; ``done`` means stop routing."""
        node_cfg = self.graph.nodes[node_name]
        stage = load_stage_class(node_cfg.target, recipe_dir=self.recipe_dir)()
        agent = self.agent
        if node_cfg.skill:
            agent = _SkillAgent(
                agent, _find_skill_path(self.recipe_dir, node_cfg.skill)
            )
        context = StageContext(
            study_dir=self.study_dir,
            recipe_dir=self.recipe_dir,
            node_name=node_name,
            run_id=run_id,
            attempt_id=attempt_id or "attempt_000000",
            graph=self.graph,
            config=self.config,
            state=self.state,
            agent=agent,
            logger=self.logger,
            scheduler=self,
            current_trial=self.state.get_trial(trial_id) if trial_id else None,
            gpu_self_controller=gpu_self_controller,
        )
        self.state.begin_node_run(run_id)
        self._event(
            "node_started", run_id=run_id, node_name=node_name, trial_id=trial_id
        )
        try:
            result = stage.execute(context)
        except InvalidAgentResponseError as exc:
            result = StageResult(
                status="failure",
                message=str(exc),
                payload={"invalid_agent_response": True},
            )
            write_text_atomically(
                context.get_artifact_dir() / ".stage_failure.json", result.to_json()
            )
        except Exception as exc:
            self.logger.exception("ATLAS node %s failed", node_name)
            result = StageResult(status="failure", message=str(exc))
        self.state.finish_node_run(run_id, result)
        self._event(
            "node_finished",
            run_id=run_id,
            node_name=node_name,
            trial_id=trial_id,
            status=result.status,
            message=result.message,
        )
        if result.payload.get("invalid_agent_response"):
            return result, True
        if node_cfg.terminal and result.status in {"failure", "timeout"}:
            self.state.update_study_status(self.study_id, "failed")
            return result, True
        return result, False

    def run_gpu_self_controller(
        self, node_name, run_id, trial_id=None, attempt_id=None
    ):
        """Run a node inside its own GPU job, release the job, submit successors."""
        result = self.run_node(
            node_name=node_name,
            run_id=run_id,
            trial_id=trial_id,
            attempt_id=attempt_id,
            controller_mode=True,
            gpu_self_controller=True,
        )
        # Nothing observes this job externally: mark our own record finished.
        job = self.state.find_job_by_node_run(run_id)
        if job and job.status in _ACTIVE_JOB_STATUSES:
            status = (
                "failed" if result.status in {"failure", "timeout"} else "completed"
            )
            self.state.update_job_status(
                job.job_id, status, external_id=job.external_id
            )
            self._event(
                "gpu_self_controller_job_finished",
                job_id=job.job_id,
                run_id=run_id,
                status=status,
            )
        self._maybe_finalize_deferred_study()
        self._submit_pending_trial_nodes()
        return result

    def run_trial_commands(self, trial_id: str, commands, cwd, timeout=None):
        """Run a trial's commands, checking keypoints for an early stop as they run."""

        def on_poll(is_running) -> bool:
            try:
                self._maybe_check_keypoints(trial_id, is_still_running=is_running)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("In-job early-stop check failed: %s", exc)
            return self.state.get_trial(trial_id).status == "early_stopped"

        return run_supervised(
            commands, cwd, timeout, on_poll, self.get_gpu_monitor_interval_sec()
        )

    def _schedule_next(
        self, current_node, result, current_trial_id, controller_mode=False
    ) -> None:
        """Route a finished node's result onward, looping over ready local nodes."""
        while not self._stop_requested():
            if current_node == "run_trial" and current_trial_id:
                trial = self.state.get_trial(current_trial_id)
                if result.status in {"failure", "timeout", "success", "early_stopped"}:
                    trial.recovery_active = result.status in {"failure", "timeout"}
                    self.state.update_trial(trial)
            payload_trial_id = result.payload.get("trial_id")
            if isinstance(payload_trial_id, str) and payload_trial_id:
                current_trial_id = payload_trial_id
            if result.next_node:
                next_node = result.next_node
            elif (
                current_node == "propose_trial"
                and result.status == "duplicate"
                and "duplicate" not in self.graph.nodes[current_node].on
            ):
                next_node = None
            else:
                next_node = self.graph.route(current_node, result.status)
            if next_node is None:
                if self._has_inflight_trial_work():
                    event = "study_completion_deferred"
                else:
                    self.state.update_study_status(self.study_id, "completed")
                    event = "study_completed"
                self._event(event, current_node=current_node, status=result.status)
                return
            # A proposal is study-scoped and must not inherit the triggering trial.
            if next_node == "propose_trial":
                current_trial_id = None
            attempt = 0
            if current_trial_id:
                trial = self.state.get_trial(current_trial_id)
                attempt = trial.attempt_count + (next_node == "run_trial")
            next_run_id = self._new_node_run(next_node, current_trial_id, attempt)
            if not (
                self.graph.nodes[next_node].execution == "local"
                and controller_mode
                and self.state.claim_pending_node_run(next_run_id)
            ):
                return
            try:
                result, done = self._execute_node_stage(
                    next_node, next_run_id, current_trial_id, f"attempt_{attempt:06d}"
                )
            except Exception as exc:
                self._fail_running_node(next_run_id, exc)
                raise
            if done:
                return
            current_node = next_node

    def _fail_running_node(self, run_id: str, exc: Exception) -> None:
        """Record a failure for a claimed node run that raised before finishing."""
        current = self.state.get_node_run(run_id)
        if current and current["status"] == "running":
            self.state.finish_node_run(
                run_id, StageResult(status="failure", message=str(exc))
            )

    # ------------------------------------------------------------- budget
    def should_stop(self) -> bool:
        """Return whether a stop request, completion or a budget limit applies."""
        if self._stop_requested():
            return True
        study = self.state.get_study(self.study_id)
        if study.status == "completed":
            return True
        if 0 < self._budget("max_wallclock_hours") <= _hours_since(study.created_at):
            return True
        if (
            0
            < self._budget("max_gpu_hours")
            <= self.state.compute_trial_gpu_hours(self.study_id)
        ):
            return True
        trials = self.state.list_trials(self.study_id)
        if len(trials) >= self._budget("max_trials") > 0:
            return True
        if (
            sum(t.status in _FAILED_TRIAL_STATUSES for t in trials)
            >= self._budget("max_failures")
            > 0
        ):
            return True
        streak = 0
        for trial in reversed(trials):
            if trial.status == "accepted":
                break
            streak += trial.status == "rejected"
        return bool(trials) and streak >= self._budget("no_improve_stop") > 0

    def _has_inflight_trial_work(self) -> bool:
        """Return whether any trial job is active or a trial node run is open."""
        return bool(self._active_trial_jobs()) or any(
            run["trial_id"] is not None and run["status"] in _OPEN_RUN_STATUSES
            for run in self.state.list_node_runs(self.study_id)
        )

    def _maybe_finalize_deferred_study(self) -> bool:
        """Complete a deferred study once no trial work or pending run remains."""
        deferred = False
        for event in reversed(self.state.list_events(self.study_id)):
            kind = event.get("event_type")
            if kind in {
                "study_completion_deferred",
                "study_completed",
                "study_resumed",
            }:
                deferred = kind == "study_completion_deferred"
                break
        if (
            not deferred
            or self.state.get_study(self.study_id).status == "completed"
            or self._has_inflight_trial_work()
            or self.state.get_pending_node_runs(self.study_id)
        ):
            return False
        self.state.update_study_status(self.study_id, "completed")
        self._event("study_completed", deferred_finalization=True)
        return True

    # --------------------------------------------------------------- jobs
    def _reconcile_unreconciled_terminal_jobs(
        self, trial_id=None, include_trial_jobs=True
    ) -> None:
        """Replay reconciliation for terminal jobs whose node run is still open."""
        for job in self.state.list_jobs(self.study_id):
            if (
                job.job_type == "tick"
                or job.status not in _TERMINAL_JOB_STATUSES
                or (job.status == "cancelled" and job.external_id is None)
                or not job.node_run_id
                or (trial_id is not None and job.trial_id != trial_id)
                or (not include_trial_jobs and job.job_type == "trial")
            ):
                continue
            node_run = self.state.get_node_run(job.node_run_id)
            if node_run and node_run["status"] in _OPEN_RUN_STATUSES:
                self._reconcile_terminal_job(job, job.status)

    def _reconcile_jobs(self, jobs: list[JobRecord], tick: bool = False) -> None:
        """Ask the agent for ``jobs``' statuses and apply what changed."""
        statuses = self._query_job_statuses(jobs) if jobs else None
        for job in jobs if statuses else []:
            status = statuses[job.job_id]
            if tick and status in {"unknown", job.status}:
                continue
            self.state.update_job_status(
                job.job_id, status, external_id=job.external_id
            )
            if tick:
                self._event(
                    "tick_job_state_reconciled",
                    job_id=job.job_id,
                    external_id=job.external_id,
                    previous_status=job.status,
                    status=status,
                    source="agent",
                )
            elif status in _TERMINAL_JOB_STATUSES:
                self._reconcile_terminal_job(job, status)

    def _refresh_active_jobs(self, trial_id=None, include_trial_jobs=True) -> None:
        """Query the agent for active non-tick jobs and reconcile those that ended."""
        self._reconcile_unreconciled_terminal_jobs(trial_id, include_trial_jobs)
        self._reconcile_jobs(
            [
                job
                for job in self.state.list_active_jobs(self.study_id)
                if job.job_type != "tick"
                and (trial_id is None or job.trial_id == trial_id)
                and (include_trial_jobs or job.job_type != "trial")
            ]
        )

    def reconcile_tick_jobs(self, exclude_job_id: str | None = None) -> None:
        """Correct the recorded status of tick jobs that died (via the agent)."""
        self._reconcile_jobs(
            [
                job
                for job in self.state.list_active_jobs(self.study_id)
                if job.job_type == "tick"
                and job.job_id != exclude_job_id
                and job.external_id
            ],
            tick=True,
        )

    def _query_job_statuses(self, jobs) -> dict[str, str] | None:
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
            result = self._run_submission_action("status", {"jobs": payload})
        except Exception as exc:
            self.logger.warning("Job status agent failed: %s", exc)
            return None
        reported = {
            str(item.get("job_id")): str(item.get("status", "unknown"))
            for item in result.get("jobs", [])
            if isinstance(item, dict)
        }
        return {
            job.job_id: (
                reported[job.job_id]
                if reported.get(job.job_id) in _JOB_STATUSES
                else "unknown"
            )
            for job in jobs
        }

    def _budget_context(self) -> dict:
        """Summarize budget limits and what remains, for the submission agent."""
        trials = self.state.list_trials(self.study_id)
        failed = sum(t.status in _FAILED_TRIAL_STATUSES for t in trials)
        active = len(self._active_trial_jobs())
        elapsed = _hours_since(self.state.get_study(self.study_id).created_at)
        used_gpu = self.state.compute_trial_gpu_hours(self.study_id)

        def left(key, used):
            limit = self._budget(key)
            return max(0, limit - used) if limit > 0 else None

        return {
            "limits": {
                k: getattr(self.config.atlas.budget, k, None) for k in _BUDGET_KEYS
            },
            "trials_used": len(trials),
            "remaining_trials": left("max_trials", len(trials)),
            "failed_trials": failed,
            "remaining_failures": left("max_failures", failed),
            "active_trial_jobs": active,
            "remaining_parallel_slots": max(
                0, self._budget("max_parallel_trials", 1) - active
            ),
            "elapsed_wallclock_hours": elapsed,
            "remaining_wallclock_hours": left("max_wallclock_hours", elapsed),
            "used_gpu_hours": used_gpu,
            "remaining_gpu_hours": left("max_gpu_hours", used_gpu),
        }

    def _run_submission_action(self, operation: str, context: dict) -> dict:
        """Ask the coding agent to ``submit`` or report the ``status`` of jobs."""
        instructions = str(
            getattr(self.config.atlas.submission, "instructions", "") or ""
        )
        prompt = load_prompt("job_operate", instructions=instructions or "(none)")
        request_context = {
            "operation": operation,
            "instructions": instructions,
            "budget": self._budget_context(),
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
            self.study_dir / "agent" / "submission" / f"{operation}_{uuid.uuid4().hex}"
        )
        response = self.agent.run(request, artifact_dir=artifact_dir)
        if response.status != "success":
            raise RuntimeError(
                f"Job {operation} agent failed: {response.message}: {response.content}"
            )
        if not response.structured:
            raise RuntimeError(
                f"Job {operation} agent returned invalid JSON: {response.content}"
            )
        return response.structured

    def submit_job(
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
        job_metadata = {**(metadata or {}), "environment": env or {}, "name": name}
        now = get_utc_now()
        job = JobRecord(
            job_id=job_id,
            study_id=self.study_id,
            trial_id=trial_id,
            node_run_id=node_run_id,
            backend="pending",
            external_id=None,
            status="submitting",
            command_json=json.dumps(
                {"command": command, "metadata": job_metadata},
                ensure_ascii=False,
                default=str,
            ),
            resources_json=json.dumps(resources.__dict__, ensure_ascii=False),
            workdir=str(workdir),
            stdout_path=str(stdout),
            stderr_path=str(stderr),
            job_type=job_type,
            created_at=now,
            updated_at=now,
        )
        self.state.create_job(job)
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
                "resource_limits": resources.__dict__,
                "metadata": job_metadata,
            }
        }
        try:
            result = self._run_submission_action("submit", context)
        except SubmissionCancelledError:
            self.state.update_job_status(job_id, "cancelled")
            raise
        if result.get("status") != "submitted" or not result.get("external_id"):
            self.state.update_job_status(job_id, "failed")
            raise RuntimeError(
                f"Job submission failed: {result.get('message', result)}"
            )
        backend = str(result.get("backend") or "custom")
        external_id = str(result["external_id"])
        self.state.update_job_status(
            job_id, "submitted", external_id=external_id, backend=backend
        )
        return replace(
            job,
            backend=backend,
            external_id=external_id,
            status="submitted",
            updated_at=get_utc_now(),
        )

    def _reconcile_terminal_job(self, job: JobRecord, status: str) -> None:
        """Finish a job's open node run from its terminal status and route onward."""
        if not job.node_run_id:
            return
        node_run = self.state.get_node_run(job.node_run_id)
        if not node_run or node_run["status"] not in _OPEN_RUN_STATUSES:
            return
        result = _external_job_result(status)
        if job.trial_id:
            trial = self.state.get_trial(job.trial_id)
            if trial.status == "early_stopped":  # the keypoint agent's decision wins
                result = StageResult(
                    status="early_stopped",
                    message="Trial early stopped by keypoint agent",
                    payload={"trial_id": job.trial_id},
                )
            elif status != "completed":
                trial.status = "timeout" if status == "timeout" else "failed"
                self.state.update_trial(trial)
        if not self.state.finish_node_run(job.node_run_id, result):
            return  # another tick finished this run first; do not route twice
        self._event(
            "node_finished",
            run_id=job.node_run_id,
            node_name=node_run["node_name"],
            trial_id=node_run["trial_id"],
            status=result.status,
            message=result.message,
        )
        self._schedule_next(
            node_run["node_name"], result, node_run["trial_id"], controller_mode=True
        )

    def _advance_local_ready_nodes(self, trial_id: str | None = None) -> None:
        """Run pending local node runs of ``trial_id`` (or study-wide)."""
        busy = set()
        if trial_id is None:  # trials with an active job keep their local node
            busy = {j.trial_id for j in self._active_trial_jobs()}
        for node_run in self.state.get_pending_node_runs(self.study_id):
            run_trial_id = node_run["trial_id"]
            if (
                (trial_id is None and run_trial_id in busy)
                or (trial_id is not None and run_trial_id != trial_id)
                or self.graph.nodes[node_run["node_name"]].execution != "local"
                or not self.state.claim_pending_node_run(node_run["run_id"])
            ):
                continue
            try:
                self.run_node(
                    node_name=node_run["node_name"],
                    run_id=node_run["run_id"],
                    trial_id=run_trial_id,
                    attempt_id=f"attempt_{int(node_run['attempt']):06d}",
                    controller_mode=True,
                )
            except Exception as exc:
                self._fail_running_node(node_run["run_id"], exc)
                raise
            self._submit_pending_trial_nodes()

    # ------------------------------------------------------- early stopping
    def _call_keypoint_agent(
        self, trial, prompt: str, artifact_dir: Path
    ) -> dict | None:
        """Ask the agent for a stop decision; ``None`` if its reply was invalid."""
        request = AgentRequest(
            task="early_stop",
            objective=prompt,
            context_files={"early_stop_instructions": prompt},
            allowed_actions=["read_only"],
            output_schema=load_schema("early_stop"),
            resume_thread_id=getattr(trial, "codex_thread_id", None),
        )
        response = self.agent.run(request, artifact_dir=artifact_dir)
        if response.status != "success":
            self.logger.warning(
                "Invalid early-stop decision for %s; leaving keypoint unchecked.",
                trial.trial_id,
            )
            return None
        result = dict(response.structured)
        result["key_metrics"] = convert_pairs_to_dict(result["key_metrics"])
        (artifact_dir / "decision.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    def _stop_trial_early(self, trial, trial_dir: Path, decision: dict) -> None:
        """Mark the trial ``early_stopped`` and ask its GPU job to stop training."""
        reason = str(decision.get("reason", "No reason provided"))
        metrics = json.dumps(
            decision.get("key_metrics", {}), ensure_ascii=False, indent=2
        )
        (trial_dir / "EARLY_STOPPED.md").write_text(
            f"# Early Stopped\n\n**Reason:** {reason}\n\n"
            f"**Key Metrics:**\n```json\n{metrics}\n```\n",
            encoding="utf-8",
        )
        trial.status = "early_stopped"
        self.state.update_trial(trial)
        self.logger.info("Early stopping %s: %s", trial.trial_id, reason[:120])
        # The supervising worker sees the trial status and stops its training child.
        (trial_dir / "EARLY_STOP_REQUESTED").write_text(reason, encoding="utf-8")

    def _trial_progress(self, trial, trial_dir: Path):
        """Return ``(current, total_epochs, metrics_csv)`` of a trial, or ``None``."""
        total_epochs = 0
        train_cfg_path = trial_dir / "resolved_training_config.yaml"
        if train_cfg_path.exists():
            try:
                trainer = (
                    yaml.safe_load(train_cfg_path.read_text(encoding="utf-8")) or {}
                ).get("trainer") or {}
                total_epochs = int(trainer.get("max_epochs") or 0)
            except Exception:
                pass
        candidates = sorted(
            trial_dir.glob("exp/csv_logs/**/metrics.csv"),
            key=lambda p: p.stat().st_mtime,
        )
        if not candidates:
            return None
        current = {
            k: _latest_progress(candidates[-1], c) for k, c in _PROGRESS_COLUMNS.items()
        }
        try:
            current["elapsed_time"] = int(_hours_since(trial.updated_at) * 3600)
        except (AttributeError, TypeError, ValueError):
            current["elapsed_time"] = None
        return current, total_epochs, candidates[-1]

    def _maybe_check_keypoints(self, trial_id: str, is_still_running=None) -> None:
        """Ask the agent whether to stop a running trial at a due progress keypoint."""
        cfg = getattr(self.config.atlas, "early_stopping", None)
        if cfg is not None and not bool(getattr(cfg, "enabled", True)):
            return
        trial = self.state.get_trial(trial_id)
        if trial.status != "running":
            return
        trial_dir = self.study_dir / "trials" / trial_id
        progress = self._trial_progress(trial, trial_dir)
        if progress is None:
            return
        current, total_epochs, metrics_csv = progress
        intervals = self._early_stop_intervals(total_epochs)
        due = [
            (kind, (current[kind] // interval) * interval)
            for kind, interval in intervals.items()
            if interval and current[kind] is not None and current[kind] >= interval
        ]
        if not due:
            return
        kp_file = trial_dir / "keypoints_checked.json"
        with FileLock(trial_dir / ".lock_keypoints"):
            try:
                checked = json.loads(kp_file.read_text(encoding="utf-8"))
            except Exception:
                checked = {}
            if isinstance(checked, list):  # version 1 recorded epoch thresholds only
                checked = {"epoch": checked}
            checked = {k: [int(v) for v in checked.get(k) or []] for k in intervals}
            unchecked = [(k, t) for k, t in due if t not in checked[k]]
            if not unchecked:
                return
            result = self._check_keypoint(
                trial, trial_dir, unchecked, current, total_epochs, metrics_csv
            )
            if result is None:
                return
            for k, t in unchecked:
                checked[k].append(t)
            kp_file.write_text(
                json.dumps(checked, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if result.get("should_stop"):
            if is_still_running is not None and not is_still_running():
                self.logger.info(
                    "Discarding early-stop decision for %s: training already finished.",
                    trial_id,
                )
                return
            self._stop_trial_early(trial, trial_dir, result)

    def _check_keypoint(
        self, trial, trial_dir, unchecked, current, total_epochs, metrics_csv
    ):
        """Record the due keypoints and ask the agent for its stop decision."""
        triggers = [
            {
                "kind": k,
                "target": t,
                "label": _KEYPOINT_LABELS[k].format(
                    target=t, total_epochs=total_epochs
                ),
            }
            for k, t in unchecked
        ]
        epoch = current["epoch"]
        progress = ", ".join(
            f"{name}={'unknown' if value is None else value}"
            for name, value in (
                ("epoch", None if epoch is None else f"{epoch}/{total_epochs}"),
                ("iteration", current["iteration"]),
                ("elapsed_gpu_runtime_sec", current["elapsed_time"]),
            )
        )
        kp_dir = trial_dir / "keypoints" / f"{unchecked[0][0]}_{unchecked[0][1]:06d}"
        kp_dir.mkdir(parents=True, exist_ok=True)
        (kp_dir / "triggers.json").write_text(
            json.dumps(
                {
                    "triggers": triggers,
                    "current_epoch": epoch,
                    "current_iteration": current["iteration"],
                    "elapsed_gpu_runtime_sec": current["elapsed_time"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        labels = ", ".join(t["label"] for t in triggers)
        self.logger.info("Keypoint check for %s: %s", trial.trial_id, labels)
        prompt = load_prompt(
            "early_stop",
            trial_id=trial.trial_id,
            labels=labels,
            progress=progress,
            trial_dir=trial_dir,
            metrics_csv=metrics_csv,
            study_dir=self.study_dir,
        )
        return self._call_keypoint_agent(trial, prompt, kp_dir)

    # ----------------------------------------------------------- scheduling
    def _maybe_schedule_parallel_proposals(self) -> None:
        """Create ``propose_trial`` runs for the open parallel slots."""
        if (
            "propose_trial" not in self.graph.nodes
            or self.get_bootstrap_node_name() != "propose_trial"
            or self.should_stop()
        ):
            return
        with FileLock(self.study_dir / ".lock_proposal_scheduler"):
            runs = self.state.list_node_runs(self.study_id)
            open_runs = [r for r in runs if r["status"] in _OPEN_RUN_STATUSES]
            queued_run_trials = sum(
                r["node_name"] == "run_trial"
                and r["status"] == "pending"
                and self.state.find_job_by_node_run(r["run_id"]) is None
                for r in runs
            )
            proposals = sum(r["node_name"] == "propose_trial" for r in open_runs)
            debugs = sum(r["node_name"] == "debug_trial" for r in open_runs)
            occupied = len(self._active_trial_jobs()) + queued_run_trials
            open_slots = (
                self._budget("max_parallel_trials", 1) - occupied - proposals - debugs
            )
            if self._budget("max_trials") > 0:
                reserved = len(self.state.list_trials(self.study_id)) + proposals
                open_slots = min(open_slots, self._budget("max_trials") - reserved)
            for _ in range(max(0, open_slots)):
                self._new_node_run("propose_trial")

    def _submit_pending_trial_nodes(self) -> None:
        """Submit pending ``execution: submission`` node runs under the submit lock."""
        if self._stop_requested():
            return
        with FileLock(self.study_dir / ".lock_trial_submit"):
            try:
                self._submit_pending_trial_nodes_locked()
            except SubmissionCancelledError:
                return

    def _submit_pending_trial_nodes_locked(self) -> None:
        """Submit pending submission nodes in order while parallel slots remain."""
        active = len(self._active_trial_jobs())
        for node_run in self.state.get_pending_node_runs(self.study_id):
            node_cfg = self.graph.nodes[node_run["node_name"]]
            if node_cfg.execution == "local":
                continue
            if active >= self._budget("max_parallel_trials", 1):
                return
            existing = self.state.find_job_by_node_run(node_run["run_id"])
            if existing is not None and not (
                existing.status == "cancelled" and existing.external_id is None
            ):
                continue
            trial_id, run_id = node_run["trial_id"], node_run["run_id"]
            attempt_id = f"attempt_{int(node_run['attempt'] or 0):06d}"
            marker_dir = self.study_dir / "node_runs" / run_id
            out_dir = marker_dir
            if trial_id:
                out_dir = self.study_dir / "trials" / trial_id / "attempts" / attempt_id
            command = self._build_node_worker_command(
                node_run["node_name"], run_id, trial_id, attempt_id
            )
            job = self.submit_job(
                job_id=f"job_{uuid.uuid4().hex}",
                job_type="trial",
                name=self._build_job_name(node_run["node_name"], trial_id),
                command=command,
                workdir=self.recipe_dir,
                stdout=out_dir / "stdout.log",
                stderr=out_dir / "stderr.log",
                resources=self.trial_resources_default.merge_with(node_cfg.resources),
                env=_worker_env(),
                metadata={"marker_dir": str(marker_dir)},
                trial_id=trial_id,
                node_run_id=run_id,
            )
            active += 1
            self._event(
                "job_submitted",
                run_id=run_id,
                node_name=node_run["node_name"],
                trial_id=trial_id,
                backend=job.backend,
                external_id=job.external_id,
                command=" ".join(shlex.quote(part) for part in command),
            )

    def _resume_stopped_study_if_needed(self) -> None:
        """Re-open a ``stopped`` study and retry its invalid-agent-response node."""
        if self.state.get_study(self.study_id).status != "stopped":
            return
        self.state.update_study_status(self.study_id, "running")
        self._event("study_resumed")
        runs = self.state.list_node_runs(self.study_id)
        if self._has_inflight_trial_work() or any(
            r["status"] in _OPEN_RUN_STATUSES for r in runs
        ):
            return

        def invalid_response(run) -> bool:
            try:
                payload = json.loads(run.get("result_payload_json") or "{}")
            except json.JSONDecodeError:
                return False
            payload = payload.get("payload", {})
            return isinstance(payload, dict) and bool(
                payload.get("invalid_agent_response")
            )

        failed = [r for r in runs if r["status"] == "failed" and invalid_response(r)]
        if not failed:
            return
        latest = max(
            failed,
            key=lambda r: (
                r.get("finished_at") or "",
                r.get("started_at") or "",
                r["run_id"],
            ),
        )
        self._new_node_run(
            latest["node_name"],
            latest["trial_id"],
            int(latest.get("attempt") or 0),
            resumed_after_invalid_agent_response=True,
        )

    def tick(self, trial_id: str | None = None) -> None:
        """Run one scheduler cycle: bootstrap, reconcile jobs, schedule, advance."""
        if self._stop_requested():
            return
        if trial_id is None:
            self._resume_stopped_study_if_needed()
            if not self.state.list_node_runs(self.study_id):
                self.state.create_node_run(
                    f"run_{uuid.uuid4().hex}",
                    self.study_id,
                    self.get_bootstrap_node_name(),
                )
        # A controller tick reconciles trial jobs too: in self-controller mode
        # no per-trial monitor would otherwise notice a finished Slurm job.
        self._refresh_active_jobs(trial_id=trial_id, include_trial_jobs=True)
        if trial_id is None:
            self._maybe_schedule_parallel_proposals()
        self._submit_pending_trial_nodes()
        self._advance_local_ready_nodes(trial_id=trial_id)
        self._submit_pending_trial_nodes()
        if trial_id is None:
            self._maybe_finalize_deferred_study()
