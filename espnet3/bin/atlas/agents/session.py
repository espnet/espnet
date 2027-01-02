"""Study-scoped session handling for stateful agent backends."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path

from filelock import FileLock

from espnet3.bin.atlas.core import InvalidAgentResponseError, SubmissionCancelledError
from espnet3.bin.atlas.core.models import AgentRequest, AgentResponse
from espnet3.bin.atlas.core.utils import write_text_atomically
from espnet3.bin.atlas.resources import load_prompt


class StudySessionAgentClient:
    """Wrap an agent client to reuse one resumable agent session per study."""

    def __init__(
        self,
        delegate,
        state,
        study_id: str,
        study_dir: Path,
        recipe_dir: Path,
        configured_session_id=None,
    ) -> None:
        """Wrap ``delegate`` with study-scoped session reuse."""
        self._delegate = delegate
        self._state = state
        self._study_id = study_id
        self._configured_session_id = str(configured_session_id or "").strip() or None
        self._study_dir = Path(study_dir)
        self._recipe_dir = Path(recipe_dir)
        self._lock_path = self._study_dir / ".lock_agent_session"
        self.session_id = self._configured_session_id or state.get_agent_session_id(
            study_id
        )

    @contextlib.contextmanager
    def lock_session(self):
        """Hold the study's agent-session lock and refresh ``self.session_id``."""
        with FileLock(self._lock_path):
            persisted = self._state.get_agent_session_id(self._study_id)
            self.session_id = self._configured_session_id or persisted
            if self._configured_session_id and self._configured_session_id != persisted:
                self._state.set_agent_session_id(
                    self._study_id, self._configured_session_id
                )
            yield self.session_id

    def run(self, request: AgentRequest, artifact_dir=None) -> AgentResponse:
        """Run one request through the shared session, persisting and validating it."""
        with self.lock_session():
            if request.task == "job_submit" and (self._study_dir / "STOP").exists():
                raise SubmissionCancelledError("Study stopped before job submission")
            # A study session deliberately overrides trial-local sessions so every
            # proposal, reflection, and debug action shares one conversation.
            if self.session_id:
                request = replace(request, resume_thread_id=self.session_id)
            request = replace(
                request,
                objective=(
                    (
                        request.objective.strip() + "\n\n"
                        if request.task.startswith("job_") and request.objective.strip()
                        else ""
                    )
                    + load_prompt(
                        "study_context",
                        objective=self._study_dir / "program.md",
                        knowledge_pack=(
                            self._study_dir / "knowledge" / "knowledge_pack.md"
                        ),
                        trial_history=self._study_dir / "trials.csv",
                        atlas_config=self._study_dir / "atlas.yaml",
                        graph=self._study_dir / "graph.yaml",
                        recipe_dir=self._recipe_dir,
                    )
                ),
                knowledge="",
                trial_history_csv="",
            )
            response = self._delegate.run(request, artifact_dir=artifact_dir)
            if self.session_id is None and response.thread_id:
                self.session_id = response.thread_id
                self._state.set_agent_session_id(self._study_id, self.session_id)
            if response.status != "success" and response.artifacts.get("parse_error"):
                reason = (
                    f"Agent reply violated its schema for {request.task}: "
                    f"{response.message}"
                )
                write_text_atomically(self._study_dir / "STOP", reason + "\n")
                self._state.update_study_status(self._study_id, "stopped")
                self._state.append_event(
                    self._study_id,
                    "agent_invalid_response",
                    {
                        "task": request.task,
                        "message": reason,
                        "artifacts": response.artifacts,
                    },
                )
                raise InvalidAgentResponseError(reason)
            if response.status == "success" and self.session_id:
                self._state.mark_agent_context_initialized(self._study_id)
            return response
