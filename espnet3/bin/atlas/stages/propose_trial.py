"""Propose the next hyperparameter trial."""

from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import AgentRequest, StageResult, Trial
from espnet3.bin.atlas.core.utils import (
    convert_pairs_to_dict,
    get_utc_now,
    read_optional,
    save_yaml,
    split_patch_by_search_space,
)
from espnet3.bin.atlas.resources import load_schema
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.recipe_configs import (
    base_config_text,
    resolve_config,
    runtime_patch,
    strip_runtime_keys,
    write_resolved_config,
)

ALLOWED_ACTIONS_BY_APPLICATION = {
    "hyperparameter_search": ["config_patch_only"],
    "architecture_search": ["config_patch", "implement_code", "pixi_add"],
}
_KNOWN_EXTRA_STAGES = frozenset(
    {
        "create_dataset",
        "train_tokenizer",
        "collect_stats",
        "implement_code",
        "write_files",
    }
)
_CODE_STAGES = frozenset({"implement_code", "write_files"})
_INFLIGHT_STATUSES = frozenset({"running", "proposing", "proposed"})
_BASE_CONFIGS_PREAMBLE = (
    "## Base configs\n"
    "Runtime keys (exp_dir, stats_dir, recipe_dir, data_dir, exp_tag, inference_dir) "
    "are injected automatically — do NOT include them in your patches.\n",
    "Locked training keys: trainer.max_epochs, dataloader.*, dataset.train, and "
    "dataset.valid. Do not propose patches for them.\n",
)


def _normalize_trial_config(value, trial_dir: Path):
    """Remove trial-specific paths before comparing effective configs."""
    if isinstance(value, dict):
        return {
            key: _normalize_trial_config(item, trial_dir)
            for key, item in value.items()
            if key not in {"exp_dir", "exp_tag", "recipe_dir", "data_dir"}
        }
    if isinstance(value, list):
        return [_normalize_trial_config(item, trial_dir) for item in value]
    if isinstance(value, str):
        return value.replace(str(trial_dir), "<trial_dir>")
    return value


def _compute_config_signature(config, trial_dir: Path) -> str:
    """Create a stable signature for a resolved training config."""
    plain = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    normalized = _normalize_trial_config(plain, trial_dir)
    # Logger names identify runs, not training experiments.
    if isinstance(normalized.get("trainer"), dict):
        normalized["trainer"].pop("logger", None)
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False, default=str)


class ProposeTrialStage(BaseStage):
    """Create a new Trial from the agent's proposed config patch."""

    study_lock_name = "study_controller"

    def _should_reuse_current_trial(self, context, trial: Trial | None) -> bool:
        """Return whether a ``proposing`` trial without a config is reused."""
        return bool(
            trial and trial.status == "proposing" and not trial.resolved_config_path
        )

    def _ensure_provisional_trial(self, context, latest_trial, trials) -> Trial:
        """Reserve a trial, retaining its ID when JSON generation needs repair."""
        if self._should_reuse_current_trial(context, latest_trial):
            return latest_trial
        trial_id = f"trial_{len(trials) + 1:06d}"
        trial_dir = context.study_dir / "trials" / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)
        trial = Trial(
            trial_id=trial_id,
            study_id=str(context.scheduler.study_id),
            status="proposing",
            config_patch={},
            resolved_config_path=None,
            rationale="",
            expected_effect="",
            risk="",
            score=None,
            score_name=str(context.config.atlas.metric.name),
            decision=None,
            parent_trial_id=latest_trial.trial_id if latest_trial else None,
            attempt_count=0,
            created_at=get_utc_now(),
            updated_at=get_utc_now(),
        )
        context.state.create_trial(trial)
        save_yaml(
            trial_dir / "trial.yaml",
            {"trial_id": trial_id, "status": trial.status, "pending_agent": None},
        )
        return trial

    def _cancel(self, context, trial, status, message) -> StageResult:
        """Cancel the provisional trial and return a failure/duplicate result."""
        trial.status = "cancelled"
        context.state.update_trial(trial)
        return StageResult(
            status=status, message=message, payload={"trial_id": trial.trial_id}
        )

    def _build_request(self, context, trial_dir, trials, trial_id, allowed_actions):
        """Build the proposal request from the objective, knowledge and base configs."""
        inflight_patches = [
            strip_runtime_keys(t.config_patch)
            for t in trials
            if t.status in _INFLIGHT_STATUSES and t.trial_id != trial_id
        ]
        knowledge = read_optional(context.study_dir / "knowledge" / "knowledge_pack.md")
        checklist_path = context.recipe_dir / "src-checklist.md"
        if checklist_path.is_file():
            knowledge += (
                "\n\n## Required persistent checklist (read and update after a trial)\n"
                f"Path: {checklist_path}\n\n"
                + checklist_path.read_text(encoding="utf-8")
            )
        repo_context = "\n\n".join(
            [
                *_BASE_CONFIGS_PREAMBLE,
                "### training config\n```yaml\n"
                + base_config_text(context, "training")
                + "```",
                "### Fixed inference config (immutable; do not propose patches)\n"
                "```yaml\n" + base_config_text(context, "inference") + "```",
                "### Fixed metrics config (immutable; do not propose patches)\n"
                "```yaml\n" + base_config_text(context, "metrics") + "```",
            ]
        )
        output_schema = load_schema("propose")
        output_schema["properties"]["extra_stages"]["description"] = (
            "list of stage names to run before train — include 'implement_code' to "
            "write/modify src/ files for a new architecture, or 'train_tokenizer' if "
            "a new tokenizer is needed"
            if "implement_code" in allowed_actions
            else "optional list of stage names to run before train, "
            "e.g. train_tokenizer"
        )
        return AgentRequest(
            task="propose",
            objective=read_optional(context.study_dir / "program.md"),
            knowledge=knowledge,
            repo_context=repo_context,
            trial_history_csv=read_optional(context.study_dir / "trials.csv"),
            latest_metrics={},
            # The skill reads logs on demand instead of copying them into the prompt.
            context_files={
                "study_dir": str(context.study_dir),
                "trial_dir": str(trial_dir),
                "training_log": str(trial_dir / "train.log"),
                "evaluation_log": str(trial_dir / "eval.log"),
                "training_metrics_csv": str(trial_dir / "training_metrics.csv"),
                "all_trials_dir": str(context.study_dir / "trials"),
                "checklist": str(checklist_path),
            },
            inflight_patches=inflight_patches,
            allowed_actions=allowed_actions,
            output_schema=output_schema,
        )

    def _find_duplicate(
        self, context, trials, trial_id, hp_patch, train_plain, code_change, rationale
    ):
        """Return the ``(trial, kind)`` that ``trial_id`` duplicates, if any."""
        trial_dir = context.study_dir / "trials" / trial_id
        candidate = _compute_config_signature(train_plain, trial_dir)
        for existing in trials:
            if existing.trial_id == trial_id or (
                existing.status == "cancelled" and existing.resolved_config_path is None
            ):
                continue
            same_patch = strip_runtime_keys(existing.config_patch) == hp_patch
            same_config = False
            path = existing.resolved_config_path
            if path is not None and path.is_file():
                existing_dir = context.study_dir / "trials" / existing.trial_id
                existing_signature = _compute_config_signature(
                    OmegaConf.load(path), existing_dir
                )
                same_config = candidate == existing_signature
            if not (same_patch or same_config):
                continue
            # A code change with a new rationale is a distinct architecture.
            if code_change and existing.rationale.strip() != rationale.strip():
                continue
            return existing, "patch" if same_patch else "effective training config"
        return None, None

    def run(self, context) -> StageResult:
        """Ask the agent for a config patch, dedupe it, and save the trial's configs."""
        if context.scheduler.should_stop():
            return StageResult(status="no_budget", message="Budget exhausted")
        trials = context.state.list_trials(context.scheduler.study_id)
        latest_trial = trials[-1] if trials else None
        if self._should_reuse_current_trial(context, context.current_trial):
            trial = context.current_trial
        else:
            trial = self._ensure_provisional_trial(context, latest_trial, trials)
        trial_id = trial.trial_id
        trial_dir = context.study_dir / "trials" / trial_id
        application = str(context.config.atlas.application)
        allowed_actions = ALLOWED_ACTIONS_BY_APPLICATION.get(
            application, ["config_patch_only"]
        )
        request = self._build_request(
            context, trial_dir, trials, trial_id, allowed_actions
        )
        response = context.agent.run(request, artifact_dir=trial_dir)
        if response.status != "success":
            return self._cancel(
                context, trial, "failure", f"Proposal agent failed: {response.message}"
            )

        structured = dict(response.structured or {})
        patch = convert_pairs_to_dict(structured["config_patches"]["training"])
        rationale = str(structured.get("rationale", response.content or ""))
        extra_stages = [
            str(s)
            for s in structured.get("extra_stages") or []
            if str(s) in _KNOWN_EXTRA_STAGES
        ]
        code_stages = _CODE_STAGES & set(extra_stages)
        if code_stages and "implement_code" not in allowed_actions:
            return self._cancel(
                context,
                trial,
                "failure",
                f"Application {application!r} does not permit code stages: "
                + ", ".join(sorted(code_stages)),
            )
        patch, removed = split_patch_by_search_space(
            patch, context.config.atlas.search_space
        )
        if not patch and removed:
            return self._cancel(
                context,
                trial,
                "failure",
                f"Patch became empty after validation. removed={removed}",
            )
        hp_patch = strip_runtime_keys(patch)
        effective_patch = {**patch, **runtime_patch(context, trial_dir, trial_id)}
        # Patch before resolving so interpolations follow the patched values.
        train_plain = resolve_config(context, "training", effective_patch)
        duplicate, kind = self._find_duplicate(
            context,
            trials,
            trial_id,
            hp_patch,
            train_plain,
            bool(code_stages),
            rationale,
        )
        if duplicate is not None:
            result = self._cancel(
                context,
                trial,
                "duplicate",
                f"Duplicate {kind}: same as {duplicate.trial_id}",
            )
            if kind != "patch":
                result.payload["duplicate_of"] = duplicate.trial_id
            return result

        training_out = trial_dir / "resolved_training_config.yaml"
        save_yaml(training_out, train_plain)
        # Evaluation is a study invariant: only runtime paths change in these.
        eval_paths = runtime_patch(context, trial_dir, trial_id, inference=True)
        inference_out = write_resolved_config(
            context, trial_dir, "inference", eval_paths
        )
        metrics_out = write_resolved_config(context, trial_dir, "metrics", eval_paths)
        hp_patch_only = strip_runtime_keys(effective_patch)
        save_yaml(trial_dir / "config_patch.yaml", hp_patch_only, resolve=False)
        (trial_dir / "rationale.md").write_text(rationale, encoding="utf-8")

        trial.status = "proposed"
        trial.config_patch = effective_patch
        trial.resolved_config_path = training_out
        trial.rationale = rationale
        trial.expected_effect = str(structured.get("expected_effect", ""))
        trial.risk = str(structured.get("risk", ""))
        trial.codex_thread_id = (
            getattr(response, "thread_id", None) or trial.codex_thread_id
        )
        trial.extra_stages = extra_stages
        save_yaml(
            trial_dir / "trial.yaml",
            {
                "trial_id": trial_id,
                "status": trial.status,
                "config_patch": hp_patch_only,
                "rationale": rationale,
                "expected_effect": trial.expected_effect,
                "risk": trial.risk,
                "removed_keys": removed,
                "extra_stages": extra_stages,
                "codex_thread_id": trial.codex_thread_id,
            },
            resolve=False,
        )
        context.state.update_trial(trial)

        next_node = None
        if code_stages:
            preferred = ("write_files", "implement_code")
            if "write_files" not in extra_stages:
                preferred = preferred[::-1]
            nodes = context.graph.nodes if context.graph is not None else preferred
            next_node = next((c for c in preferred if c in nodes), None)
        return StageResult(
            status=next_node or "success",
            next_node=next_node,
            message=f"Proposed {trial_id}",
            payload={"trial_id": trial_id},
            artifacts={
                "trial_dir": str(trial_dir),
                "training_config": str(training_out),
                "inference_config": str(inference_out),
                "metrics_config": str(metrics_out),
            },
        )
