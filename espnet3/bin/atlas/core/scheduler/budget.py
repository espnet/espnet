"""A study's budget: the configured limits and what the study has used."""

from __future__ import annotations

from typing import TYPE_CHECKING

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import FAILED_TRIAL_STATUSES
from espnet3.bin.atlas.core.utils import hours_since

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.scheduler.runtime import AtlasGraphRuntime


class Budget:
    """Read ``atlas.budget`` limits and compare them with the study's usage."""

    def __init__(self, runtime: "AtlasGraphRuntime") -> None:
        """Bind to the runtime whose config and state are consulted."""
        self.runtime = runtime

    def limit(self, key: str) -> int:
        """Return the ``atlas.budget`` limit ``key``; ``0`` means no limit."""
        return int(self.runtime.config.atlas.budget[key])

    def usage(self) -> dict:
        """Return what the study has consumed: trials, failures, jobs and hours."""
        runtime = self.runtime
        trials = runtime.state.list_trials(runtime.study_id)
        study = runtime.state.get_study(runtime.study_id)
        return {
            "trials": trials,
            "failed": sum(trial.status in FAILED_TRIAL_STATUSES for trial in trials),
            "active": len(runtime.jobs.active_trial_jobs()),
            "elapsed": hours_since(study.created_at),
            "gpu": runtime.state.compute_trial_gpu_hours(runtime.study_id),
        }

    def should_stop(self) -> bool:
        """Return whether a stop request, completion or a budget limit applies."""
        runtime = self.runtime
        if runtime.stop_requested():
            return True
        if runtime.state.get_study(runtime.study_id).status == "completed":
            return True
        usage = self.usage()
        limits = (
            ("max_wallclock_hours", usage["elapsed"]),
            ("max_gpu_hours", usage["gpu"]),
            ("max_trials", len(usage["trials"])),
            ("max_failures", usage["failed"]),
        )
        for key, value in limits:
            if 0 < self.limit(key) <= value:
                return True
        streak = 0
        for trial in reversed(usage["trials"]):
            if trial.status == "accepted":
                break
            streak += trial.status == "rejected"
        return bool(usage["trials"]) and streak >= self.limit("no_improve_stop") > 0

    def context(self) -> dict:
        """Summarize the limits and what remains of them, for the submission agent."""
        usage = self.usage()
        trials_used = len(usage["trials"])

        def remaining(key, used):
            limit = self.limit(key)
            return max(0, limit - used) if limit > 0 else None

        limits = OmegaConf.to_container(self.runtime.config.atlas.budget, resolve=True)
        parallel_slots = self.limit("max_parallel_trials") - usage["active"]
        return {
            "limits": limits,
            "trials_used": trials_used,
            "remaining_trials": remaining("max_trials", trials_used),
            "failed_trials": usage["failed"],
            "remaining_failures": remaining("max_failures", usage["failed"]),
            "active_trial_jobs": usage["active"],
            "remaining_parallel_slots": max(0, parallel_slots),
            "elapsed_wallclock_hours": usage["elapsed"],
            "remaining_wallclock_hours": remaining(
                "max_wallclock_hours", usage["elapsed"]
            ),
            "used_gpu_hours": usage["gpu"],
            "remaining_gpu_hours": remaining("max_gpu_hours", usage["gpu"]),
        }
