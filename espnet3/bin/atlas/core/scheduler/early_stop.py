"""Early stopping: ask the agent every N epochs whether a running trial should stop."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from espnet3.bin.atlas.core.models import AgentRequest
from espnet3.bin.atlas.core.study_files import TrialDir
from espnet3.bin.atlas.core.utils import (
    convert_pairs_to_dict,
    modified_time,
    read_csv,
    write_json,
)
from espnet3.bin.atlas.resources import load_prompt, load_schema

if TYPE_CHECKING:
    from espnet3.bin.atlas.core.scheduler.runtime import AtlasGraphRuntime


def read_current_epoch(trial_dir: TrialDir) -> int | None:
    """Return the epoch Lightning last logged; ``None`` before the first one."""
    metrics_files = sorted(trial_dir.metrics_files(), key=modified_time)
    if not metrics_files:
        return None
    # Lightning emits rows with only train or only validation fields.
    for row in reversed(read_csv(metrics_files[-1])):
        if row.get("epoch") not in ("", None):
            return int(float(row["epoch"]))
    return None


class EarlyStopMonitor:
    """Decide when to ask the agent; the agent decides whether to stop."""

    def __init__(self, runtime: "AtlasGraphRuntime") -> None:
        """Bind to the runtime whose config, state and agent are used."""
        self.runtime = runtime

    def check_early_stop(self, trial, trial_dir: TrialDir, is_still_running) -> None:
        """Ask once ``check_every_epochs`` epochs have passed since the last check."""
        every = int(self.runtime.config.atlas.early_stopping.check_every_epochs)
        if every == 0 or trial.status != "running":
            return
        epoch = read_current_epoch(trial_dir)
        if epoch is None:
            return
        checked_file = trial_dir.early_stop_checked
        last_checked_epoch = 0
        if checked_file.is_file():
            last_checked_epoch = json.loads(checked_file.read_text(encoding="utf-8"))
        if epoch - last_checked_epoch < every:
            return
        decision = self.ask_early_stop(trial, trial_dir, epoch)
        if decision is None:
            return
        write_json(checked_file, epoch)
        if decision["should_stop"] and is_still_running():
            self.stop_trial_early(trial, trial_dir, decision)

    def ask_early_stop(self, trial, trial_dir: TrialDir, epoch: int):
        """Ask the agent at ``epoch``; ``None`` when its reply was unusable."""
        runtime = self.runtime
        artifact_dir = trial_dir.early_stop_check(epoch)
        runtime.logger.info(
            "Early-stop check for %s at epoch %d", trial.trial_id, epoch
        )
        prompt = load_prompt(
            "early_stop",
            trial_id=trial.trial_id,
            epoch=epoch,
            trial_dir=trial_dir.path,
            study_dir=runtime.study_dir,
        )
        request = AgentRequest(
            task="early_stop",
            objective=prompt,
            context_files={"early_stop_instructions": prompt},
            allowed_actions=["read_only"],
            output_schema=load_schema("early_stop"),
            resume_thread_id=trial.codex_thread_id,
        )
        response = runtime.agent.run(request, artifact_dir=artifact_dir)
        if response.status != "success":
            runtime.logger.warning(
                "Invalid early-stop decision for %s; asking again next time.",
                trial.trial_id,
            )
            return None
        decision = dict(response.structured)
        decision["key_metrics"] = convert_pairs_to_dict(decision["key_metrics"])
        write_json(artifact_dir / "decision.json", decision)
        return decision

    def stop_trial_early(self, trial, trial_dir: TrialDir, decision: dict) -> None:
        """Mark the trial ``early_stopped`` and ask its supervisor to stop training."""
        reason = str(decision.get("reason", "No reason provided"))
        metrics = json.dumps(
            decision.get("key_metrics", {}), ensure_ascii=False, indent=2
        )
        trial_dir.early_stop_note.write_text(
            f"# Early Stopped\n\n**Reason:** {reason}\n\n"
            f"**Key Metrics:**\n```json\n{metrics}\n```\n",
            encoding="utf-8",
        )
        trial.status = "early_stopped"
        self.runtime.state.update_trial(trial)
        self.runtime.logger.info("Early stopping %s: %s", trial.trial_id, reason[:120])
        # The supervising worker sees the trial status and stops its training child.
        trial_dir.early_stop_request.write_text(reason, encoding="utf-8")
