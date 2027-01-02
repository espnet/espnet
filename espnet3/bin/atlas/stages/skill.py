"""The stage that runs a graph node's skill through the coding agent."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path

from espnet3.bin.atlas.core.models import AgentResponse, StageResult, Trial
from espnet3.bin.atlas.core.utils import to_plain_data, write_text_atomically
from espnet3.bin.atlas.stages.base import BaseStage


def build_reply_schema(node) -> dict:
    """Build the JSON Schema of a skill node's reply."""
    properties = {
        "status": {"type": "string", "enum": list(node.on) or ["terminal"]},
        "message": {"type": "string", "description": "short result description"},
        **node.output_schema,
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties),
    }


class SkillStage(BaseStage):
    """Run a node's skill; subclasses add deterministic work before and after."""

    study_lock_name = "study_controller"
    #: Trial fields a skill reply may set through ``trial_update_keys``.
    updatable_trial_fields = {field.name for field in fields(Trial)} - {
        "trial_id",
        "study_id",
        "created_at",
        "updated_at",
        "config_patch",
        "resolved_config_path",
    }

    def prepare(self, context) -> StageResult | None:
        """Run before the agent; a returned result ends the stage early."""
        return None

    def request_extras(self, context, trial) -> dict:
        """Return extra ``AgentRequest`` fields (``context_files`` are merged)."""
        return {}

    def failed(self, context, trial, response: AgentResponse) -> StageResult:
        """Turn an agent failure into the stage result."""
        return StageResult(
            status="failure", message=response.message or "Skill agent failed"
        )

    def finish(self, context, trial, status, message, reply: dict) -> StageResult:
        """Turn the validated reply into the stage result."""
        return StageResult(status=status, message=message, payload=reply)

    def run(self, context) -> StageResult:
        """Run the node's skill and apply its safe outputs to study state."""
        node = context.graph.nodes[context.node_name]
        if not node.skill:
            return StageResult(
                status="failure", message="SkillStage requires a graph skill"
            )
        early = self.prepare(context)
        if early is not None:
            return early
        trial = context.current_trial
        trial_dir = context.get_trial_dir() if trial else context.get_artifact_dir()
        output_path = None
        if node.output_file:
            relative = Path(
                node.output_file.format(trial_id=trial.trial_id if trial else "")
            )
            if relative.is_absolute() or ".." in relative.parts:
                return StageResult(
                    status="failure", message="Skill output_file must stay in study_dir"
                )
            output_path = context.study_dir / relative
            if node.reuse_output and output_path.is_file():
                return StageResult(
                    status="success",
                    message=f"Reusing the existing {relative}",
                    artifacts={node.output_key or "output": str(output_path)},
                )

        extras = self.request_extras(context, trial)
        context_files = {
            "trial_dir": str(trial_dir),
            "current_trial": (
                json.dumps(asdict(trial), indent=2, default=str) if trial else ""
            ),
            "skill_context": json.dumps(node.skill_context, indent=2),
            "code_edit_config": json.dumps(
                to_plain_data(context.config.atlas.code_edit),
                indent=2,
            ),
            "stop_after_trial": str(context.scheduler.should_stop()).lower(),
            **extras.pop("context_files", {}),
        }
        request = context.request(
            node.skill,
            context_files=context_files,
            allowed_actions=list(node.allowed_actions or ["read_only"]),
            output_schema=build_reply_schema(node),
            resume_thread_id=trial.codex_thread_id if trial else None,
            **extras,
        )
        response = context.agent.run(
            request, artifact_dir=trial_dir / node.skill if trial else trial_dir
        )
        if response.status != "success":
            if output_path and node.fallback_output:
                write_text_atomically(output_path, node.fallback_output)
                return StageResult(
                    status="terminal",
                    message="Wrote fallback output after skill agent failure",
                    artifacts={"output": str(output_path)},
                )
            return self.failed(context, trial, response)

        reply = dict(response.structured or {})
        status, message = reply.pop("status"), reply.pop("message")
        if trial is not None:
            updates = {
                key: reply[key]
                for key in node.trial_update_keys
                if key in self.updatable_trial_fields
            }
            if response.thread_id:
                updates["codex_thread_id"] = response.thread_id
            for key, value in updates.items():
                setattr(trial, key, value)
            if updates:
                context.state.update_trial(trial)

        artifacts: dict[str, str] = {}
        if output_path and node.output_key:
            text = str(reply.pop(node.output_key))
            if node.output_append and output_path.is_file():
                existing = output_path.read_text(encoding="utf-8").rstrip("\n")
                text = f"{existing}\n\n{text.strip(chr(10))}\n"
            write_text_atomically(output_path, text)
            artifacts[node.output_key] = str(output_path)
        result = self.finish(context, trial, status, message, reply)
        result.artifacts = {**artifacts, **result.artifacts}
        return result
