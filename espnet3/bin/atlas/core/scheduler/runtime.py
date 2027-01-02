"""The graph runtime: runs nodes, routes results and drives one scheduler tick."""

from __future__ import annotations

import json
import logging
import uuid
from operator import itemgetter
from pathlib import Path

from filelock import FileLock

from espnet3.bin.atlas.agents.cli import CliAgent
from espnet3.bin.atlas.agents.session import StudySessionAgentClient
from espnet3.bin.atlas.core import InvalidAgentResponseError
from espnet3.bin.atlas.core.config import load_study_config
from espnet3.bin.atlas.core.graph import load_graph, load_stage_class
from espnet3.bin.atlas.core.models import (
    ACTIVE_JOB_STATUSES,
    OPEN_RUN_STATUSES,
    Resources,
    StageContext,
    StageResult,
)
from espnet3.bin.atlas.core.scheduler.budget import Budget
from espnet3.bin.atlas.core.scheduler.controller import Controller
from espnet3.bin.atlas.core.scheduler.early_stop import EarlyStopMonitor
from espnet3.bin.atlas.core.scheduler.jobs import JobManager
from espnet3.bin.atlas.core.scheduler.skills import SkillAgent, find_skill_path
from espnet3.bin.atlas.core.scheduler.supervise import run_supervised
from espnet3.bin.atlas.core.state import StateStore
from espnet3.bin.atlas.core.study_files import StudyDir
from espnet3.bin.atlas.core.utils import write_text_atomically


class AtlasGraphRuntime:
    """Drive one study's graph: run nodes, submit jobs, reconcile, and control."""

    def __init__(
        self,
        study_dir,
        recipe_dir,
        config,
        graph,
        state,
        trial_resources,
        agent,
    ):
        """Build the runtime from a loaded config, graph, state store and agent."""
        self.study_dir = Path(study_dir).resolve()
        self.recipe_dir = Path(recipe_dir).resolve()
        self.files = StudyDir(self.study_dir)
        self.config = config
        self.graph = graph
        self.state = state
        self.trial_resources = trial_resources
        self.study_id = str(config.atlas.study_name)
        self.agent = StudySessionAgentClient(
            agent,
            state,
            self.study_id,
            self.study_dir,
            self.recipe_dir,
            configured_session_id=config.atlas.agent.session_id,
        )
        self.logger = logging.getLogger("espnet3.bin.atlas")
        self.jobs = JobManager(self)
        self.budget = Budget(self)
        self.early_stop = EarlyStopMonitor(self)
        self.controller = Controller(self)

    @classmethod
    def load(cls, study_dir, recipe_dir, agent=None) -> "AtlasGraphRuntime":
        """Rebuild the runtime from a study directory's config, graph and state."""
        study_dir = Path(study_dir).resolve()
        recipe_dir = Path(recipe_dir).resolve()
        config = load_study_config(study_dir)
        resources_config = config.atlas.submission.resources
        return cls(
            study_dir=study_dir,
            recipe_dir=recipe_dir,
            config=config,
            graph=load_graph(StudyDir(study_dir).graph, recipe_dir=recipe_dir),
            state=StateStore(study_dir),
            trial_resources=Resources.from_config(resources_config),
            agent=agent or CliAgent(config.atlas.agent, recipe_dir=recipe_dir),
        )

    # ------------------------------------------------------ public facade
    def should_stop(self) -> bool:
        """Return whether a stop request, completion or a budget limit applies."""
        return self.budget.should_stop()

    def submit_job(self, **job):
        """Submit a job through the agent; see :meth:`JobManager.submit`."""
        return self.jobs.submit(**job)

    def run(self, job_id: str | None = None, poll_interval=None) -> int:
        """Run the study controller in-process, or submit it as a tick job."""
        return self.controller.run(job_id=job_id, poll_interval=poll_interval)

    def ensure_tick_job(self) -> str | None:
        """Keep exactly one controller tick job alive; return its job id."""
        return self.controller.ensure_tick_job()

    def run_trial_commands(self, trial_id: str, commands, cwd, timeout=None):
        """Run a trial's commands, checking for an early stop as they run."""
        trial_dir = self.files.trial(trial_id)

        def on_poll(is_running) -> bool:
            trial = self.state.get_trial(trial_id)
            try:
                self.early_stop.check_early_stop(trial, trial_dir, is_running)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("In-job early-stop check failed: %s", exc)
            return self.state.get_trial(trial_id).status == "early_stopped"

        interval = self.controller.tick_interval(trial_active=True)
        return run_supervised(commands, cwd, timeout, on_poll, interval)

    def run_worker_node(self, node_name, run_id, trial_id=None, attempt_id=None):
        """Run one node as a submitted worker: self-controlled for submission nodes."""
        if self.graph.nodes[node_name].execution == "submission":
            return self.run_gpu_self_controller(
                node_name=node_name,
                run_id=run_id,
                trial_id=trial_id,
                attempt_id=attempt_id,
            )
        return self.run_node(
            node_name=node_name,
            run_id=run_id,
            trial_id=trial_id,
            attempt_id=attempt_id,
            controller_mode=False,
        )

    # ------------------------------------------------------------- helpers
    def event(self, event_type: str, **payload) -> None:
        """Append one event for this study."""
        self.state.append_event(self.study_id, event_type, payload)

    def stop_requested(self) -> bool:
        """Return whether the study's ``STOP`` file exists."""
        return self.files.stop_marker.exists()

    def stop_study(self, reason: str, **details) -> None:
        """Stop the study with ``reason``; the next ``atlas run`` resumes it."""
        write_text_atomically(self.files.stop_marker, reason + "\n")
        self.state.update_study_status(self.study_id, "stopped")
        self.event("study_stopped", reason=reason, **details)
        self.logger.error("Study stopped: %s", reason)

    def _new_node_run(self, node_name: str, trial_id=None, attempt=0, **extra) -> str:
        """Create a pending node run, record the event, and return its run id."""
        run_id = f"run_{uuid.uuid4().hex}"
        self.state.create_node_run(run_id, self.study_id, node_name, trial_id, attempt)
        self.event(
            "node_scheduled",
            run_id=run_id,
            node_name=node_name,
            trial_id=trial_id,
            **extra,
        )
        return run_id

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
            self.schedule_next(node_name, result, trial_id, controller_mode)
        return result

    def _execute_node_stage(
        self, node_name, run_id, trial_id, attempt_id, gpu_self_controller=False
    ):
        """Run one node's stage and record its events; ``done`` means stop routing."""
        node_config = self.graph.nodes[node_name]
        stage = load_stage_class(node_config.target, recipe_dir=self.recipe_dir)()
        agent = self.agent
        if node_config.skill:
            skill_path = find_skill_path(self.recipe_dir, node_config.skill)
            agent = SkillAgent(agent, skill_path)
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
        self.event(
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
        self.event(
            "node_finished",
            run_id=run_id,
            node_name=node_name,
            trial_id=trial_id,
            status=result.status,
            message=result.message,
        )
        if result.payload.get("invalid_agent_response"):
            return result, True
        if node_config.terminal and result.status in {"failure", "timeout"}:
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
        if job and job.status in ACTIVE_JOB_STATUSES:
            if result.status in {"failure", "timeout"}:
                status = "failed"
            else:
                status = "completed"
            self.state.update_job_status(
                job.job_id, status, external_id=job.external_id
            )
            self.event(
                "gpu_self_controller_job_finished",
                job_id=job.job_id,
                run_id=run_id,
                status=status,
            )
        self._maybe_finalize_deferred_study()
        self.jobs.submit_pending_trial_nodes()
        return result

    def schedule_next(
        self, current_node, result, current_trial_id, controller_mode=False
    ) -> None:
        """Route a finished node's result onward, looping over ready local nodes."""
        while not self.stop_requested():
            if self.graph.role_of(current_node) == "trial_run" and current_trial_id:
                trial = self.state.get_trial(current_trial_id)
                if result.status in {"failure", "timeout", "success", "early_stopped"}:
                    trial.recovery_active = result.status in {"failure", "timeout"}
                    self.state.update_trial(trial)
            payload_trial_id = result.payload.get("trial_id")
            if isinstance(payload_trial_id, str) and payload_trial_id:
                current_trial_id = payload_trial_id
            next_node = result.next_node or self.graph.route(
                current_node, result.status
            )
            if next_node is None:  # terminal, or no route declared for the status
                if self.state.get_study(self.study_id).status == "stopped":
                    return  # stopped by the stage; nothing more to route
                if self._has_inflight_trial_work():
                    event = "study_completion_deferred"
                else:
                    self.state.update_study_status(self.study_id, "completed")
                    event = "study_completed"
                self.event(event, current_node=current_node, status=result.status)
                return
            next_role = self.graph.role_of(next_node)
            # A proposal is study-scoped and must not inherit the triggering trial.
            if next_role == "proposal":
                current_trial_id = None
            attempt = 0
            if current_trial_id:
                trial = self.state.get_trial(current_trial_id)
                attempt = trial.attempt_count + (next_role == "trial_run")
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

    def _has_inflight_trial_work(self) -> bool:
        """Return whether any trial job is active or a trial node run is open."""
        if self.jobs.active_trial_jobs():
            return True
        return any(
            run["trial_id"] is not None and run["status"] in OPEN_RUN_STATUSES
            for run in self.state.list_node_runs(self.study_id)
        )

    def _maybe_finalize_deferred_study(self) -> bool:
        """Complete a deferred study once no trial work or pending run remains."""
        completion_events = {
            "study_completion_deferred",
            "study_completed",
            "study_resumed",
        }
        deferred = False
        for event in reversed(self.state.list_events(self.study_id)):
            if event.get("event_type") in completion_events:
                deferred = event["event_type"] == "study_completion_deferred"
                break
        if (
            not deferred
            or self.state.get_study(self.study_id).status == "completed"
            or self._has_inflight_trial_work()
            or self.state.get_pending_node_runs(self.study_id)
        ):
            return False
        self.state.update_study_status(self.study_id, "completed")
        self.event("study_completed", deferred_finalization=True)
        return True

    def _advance_local_ready_nodes(self, trial_id: str | None = None) -> None:
        """Run pending local node runs of ``trial_id`` (or study-wide)."""
        busy_trials = set()
        if trial_id is None:  # trials with an active job keep their local node
            busy_trials = {job.trial_id for job in self.jobs.active_trial_jobs()}
        for node_run in self.state.get_pending_node_runs(self.study_id):
            run_trial_id = node_run["trial_id"]
            if trial_id is None and run_trial_id in busy_trials:
                continue
            if trial_id is not None and run_trial_id != trial_id:
                continue
            if self.graph.nodes[node_run["node_name"]].execution != "local":
                continue
            if not self.state.claim_pending_node_run(node_run["run_id"]):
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
            self.jobs.submit_pending_trial_nodes()

    # ----------------------------------------------------------- scheduling
    def _maybe_schedule_parallel_proposals(self) -> None:
        """Create proposal runs for the open parallel slots."""
        proposal = self.graph.node_with_role("proposal")
        if proposal is None or self.should_stop():
            return
        with FileLock(self.study_dir / ".lock_proposal_scheduler"):
            runs = self.state.list_node_runs(self.study_id)
            open_runs = [run for run in runs if run["status"] in OPEN_RUN_STATUSES]
            roles = {
                run["run_id"]: self.graph.role_of(run["node_name"]) for run in runs
            }
            # Study-scoped preparation (such as the start node) runs alone first.
            if any(
                run["trial_id"] is None and roles[run["run_id"]] != "proposal"
                for run in open_runs
            ):
                return
            queued_trial_runs = sum(
                roles[run["run_id"]] == "trial_run"
                and run["status"] == "pending"
                and self.state.find_job_by_node_run(run["run_id"]) is None
                for run in runs
            )
            proposals = sum(roles[run["run_id"]] == "proposal" for run in open_runs)
            debugs = sum(roles[run["run_id"]] == "debug" for run in open_runs)
            occupied = len(self.jobs.active_trial_jobs()) + queued_trial_runs
            open_slots = self.budget.limit("max_parallel_trials") - occupied
            open_slots -= proposals + debugs
            if self.budget.limit("max_trials") > 0:
                reserved = len(self.state.list_trials(self.study_id)) + proposals
                open_slots = min(open_slots, self.budget.limit("max_trials") - reserved)
            for _ in range(max(0, open_slots)):
                self._new_node_run(proposal.name)

    def _resume_stopped_study_if_needed(self) -> None:
        """Re-open a ``stopped`` study and retry its invalid-agent-response node."""
        if self.state.get_study(self.study_id).status != "stopped":
            return
        self.state.update_study_status(self.study_id, "running")
        self.event("study_resumed")
        runs = self.state.list_node_runs(self.study_id)
        if self._has_inflight_trial_work() or any(
            run["status"] in OPEN_RUN_STATUSES for run in runs
        ):
            return

        def failed_on_invalid_response(run) -> bool:
            if run["status"] != "failed":
                return False
            try:
                result = json.loads(run.get("result_payload_json") or "{}")
            except json.JSONDecodeError:
                return False
            payload = result.get("payload", {})
            return isinstance(payload, dict) and bool(
                payload.get("invalid_agent_response")
            )

        failed = [run for run in runs if failed_on_invalid_response(run)]
        if not failed:
            return
        latest = max(failed, key=itemgetter("finished_at", "started_at", "run_id"))
        self._new_node_run(
            latest["node_name"],
            latest["trial_id"],
            int(latest.get("attempt") or 0),
            resumed_after_invalid_agent_response=True,
        )

    def tick(self, trial_id: str | None = None) -> None:
        """Run one scheduler cycle: bootstrap, reconcile jobs, schedule, advance."""
        if self.stop_requested():
            return
        if trial_id is None:
            self._resume_stopped_study_if_needed()
            if not self.state.list_node_runs(self.study_id):
                self._new_node_run(self.graph.start)
        # A controller tick reconciles trial jobs too: in self-controller mode
        # no per-trial monitor would otherwise notice a finished Slurm job.
        self.jobs.refresh_active(trial_id=trial_id, include_trial_jobs=True)
        if trial_id is None:
            self._maybe_schedule_parallel_proposals()
        self.jobs.submit_pending_trial_nodes()
        self._advance_local_ready_nodes(trial_id=trial_id)
        self.jobs.submit_pending_trial_nodes()
        if trial_id is None:
            self._maybe_finalize_deferred_study()
