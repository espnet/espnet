"""The study controller: the tick loop, its tick job and the handoff to a successor."""

from __future__ import annotations

import sys
import time
import uuid
from typing import TYPE_CHECKING

from filelock import FileLock

from espnet3.bin.atlas.core import SubmissionFailedError
from espnet3.bin.atlas.core.models import Resources

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.scheduler.runtime import AtlasGraphRuntime


class Controller:
    """Run the controller loop in-process or keep exactly one tick job alive."""

    def __init__(
        self, runtime: "AtlasGraphRuntime", sleep=time.sleep, clock=time.monotonic
    ) -> None:
        """Bind to the runtime; ``sleep`` and ``clock`` are injectable for tests."""
        self.runtime = runtime
        self.sleep = sleep
        self.clock = clock

    @property
    def settings(self):
        """Return ``atlas.submission.controller``."""
        return self.runtime.config.atlas.submission.controller

    def interval_seconds(self, trial_active: bool) -> int:
        """Return the configured tick interval for a busy or an idle study."""
        atlas = self.runtime.config.atlas
        if trial_active:
            return max(1, int(atlas.tick_interval_sec_trial_active))
        return max(1, int(atlas.tick_interval_sec_idle))

    def tick_interval(self, poll_interval=None, trial_active=None) -> float:
        """Return the seconds to sleep before the next tick, at least one."""
        if poll_interval:
            return float(max(1, poll_interval))
        if trial_active is None:
            runtime = self.runtime
            running = runtime.state.list_trials(runtime.study_id, status="running")
            trial_active = bool(running)
        return float(self.interval_seconds(trial_active))

    def is_finished(self) -> bool:
        """Whether the study should stop and no trial work or node run is left."""
        runtime = self.runtime
        if not runtime.should_stop():
            return False
        if runtime.state.get_pending_node_runs(runtime.study_id):
            return False
        active = runtime.state.list_active_jobs(runtime.study_id)
        return not any(job.job_type != "tick" for job in active)

    # ------------------------------------------------------------ tick jobs
    def ensure_tick_job(self, exclude_job_id: str | None = None) -> str | None:
        """Keep exactly one controller tick job alive and return its job id."""
        runtime = self.runtime
        with FileLock(runtime.study_dir / ".lock_study_controller"):
            runtime.jobs.reconcile_ticks(exclude_job_id=exclude_job_id)
            if runtime.stop_requested():
                runtime.logger.info(
                    "Study STOP file exists; no controller tick submitted."
                )
                return None
            active = [
                job
                for job in runtime.state.list_active_jobs(runtime.study_id)
                if job.job_type == "tick" and job.job_id != exclude_job_id
            ]
            if active:
                runtime.logger.info(
                    "Controller already active: %s", active[0].external_id
                )
                return active[0].job_id
            return self.register_tick_job()

    def register_tick_job(self) -> str:
        """Submit the tick job (``atlas run --job-id <id>``) through the job manager."""
        runtime = self.runtime
        job_id = f"atlas_tick_{uuid.uuid4().hex}"
        command = [sys.executable, "-m", "espnet3.bin.main", "atlas", "run"]
        command += ["--study-dir", str(runtime.study_dir)]
        command += ["--recipe-dir", str(runtime.recipe_dir)]
        command += ["--job-id", job_id]
        runtime.jobs.launch(
            job_id=job_id,
            job_type="tick",
            node_name="controller",
            command=command,
            output_dir=runtime.files.ticks / job_id,
            resources=Resources.from_config(self.settings.resources),
        )
        return job_id

    # ------------------------------------------------------------ the loop
    def run(self, job_id: str | None = None, poll_interval=None) -> int:
        """Run the controller in-process, or submit it as a tick job in queue mode."""
        settings = self.settings
        if settings.run_in == "queue" and not job_id:
            self.ensure_tick_job()
            return 0
        # Only a tick job hands over to a successor; a controller run by hand stays.
        handoff_after = int(settings.handoff_after_sec) if job_id else 0
        status = "completed"
        try:
            self.run_loop(job_id, handoff_after, poll_interval)
        except BaseException:
            status = "failed"
            raise
        finally:
            if job_id:
                self.runtime.state.update_job_status(job_id, status)
        return 0

    def run_loop(self, job_id, handoff_after, poll_interval=None) -> None:
        """Tick and sleep until ``STOP``, study completion or the handoff deadline."""
        runtime = self.runtime
        started = self.clock()

        def remaining() -> float | None:
            if not handoff_after:
                return None
            return handoff_after - (self.clock() - started)

        def past_deadline() -> bool:
            time_left = remaining()
            return time_left is not None and time_left <= 0

        consecutive_failures = 0
        while True:
            if runtime.stop_requested():
                return
            if past_deadline():
                self.ensure_tick_job(exclude_job_id=job_id)
                return
            try:
                runtime.tick()
                consecutive_failures = 0
            except SubmissionFailedError as exc:
                consecutive_failures += 1
                limit = int(runtime.config.atlas.submission.max_consecutive_failures)
                runtime.logger.warning(
                    "Tick failed to submit (%d/%d): %s",
                    consecutive_failures,
                    limit,
                    exc,
                )
                runtime.event(
                    "tick_submission_failed", error=str(exc), count=consecutive_failures
                )
                if consecutive_failures >= limit:
                    runtime.stop_study(
                        f"{limit} consecutive job submissions failed: {exc}",
                        task="job_submit",
                    )
                    return
            running = runtime.state.list_trials(runtime.study_id, status="running")
            pending = runtime.state.get_pending_node_runs(runtime.study_id)
            runtime.logger.info(
                "tick done: study=%s running_trials=%d pending_node_runs=%d",
                runtime.study_id,
                len(running),
                len(pending),
            )
            if runtime.stop_requested() or self.is_finished():
                return
            if past_deadline():
                self.ensure_tick_job(exclude_job_id=job_id)
                return
            sleep_seconds = self.tick_interval(poll_interval, bool(running))
            time_left = remaining()
            if time_left is not None:
                sleep_seconds = min(sleep_seconds, time_left)
            self.sleep(sleep_seconds)
