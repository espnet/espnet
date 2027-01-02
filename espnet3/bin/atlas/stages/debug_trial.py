"""Failure-analysis and debug stage for failed trials."""

from __future__ import annotations

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import AgentRequest, StageResult
from espnet3.bin.atlas.core.utils import (
    convert_pairs_to_dict,
    read_optional,
    save_yaml,
    split_patch_by_search_space,
)
from espnet3.bin.atlas.resources import load_prompt, load_schema
from espnet3.bin.atlas.stages.base import BaseStage
from espnet3.bin.atlas.stages.recipe_configs import (
    RUNTIME_KEYS,
    base_config_text,
    runtime_patch,
    strip_runtime_keys,
    write_resolved_config,
)
from espnet3.bin.atlas.stages.stage_status import _invalidate_stages, _read_stage_status

_INFERENCE_RUNTIME_KEYS = RUNTIME_KEYS | {"inference_dir"}


class DebugTrialStage(BaseStage):
    """Inspect failure logs and ask an agent for a patch-only retry fix."""

    def _sanitize_inference_patch(self, patch: dict) -> tuple[dict, list[str]]:
        """Remove inference patch keys that could redirect trial-owned outputs."""
        removed = [
            str(k)
            for k in patch
            if not k or str(k).split(".", 1)[0] in _INFERENCE_RUNTIME_KEYS
        ]
        return {str(k): v for k, v in patch.items() if str(k) not in removed}, removed

    def _build_request(self, context, trial) -> AgentRequest:
        """Build the debug request from the trial's logs, configs and history."""
        trial_dir = context.get_trial_dir()
        logs = {
            "trial_dir": str(trial_dir),
            "training_log": str(trial_dir / "train.log"),
            "evaluation_log": str(trial_dir / "eval.log"),
            "stage_status": str(trial_dir / "stage_status.yaml"),
            "resolved_inference_config": str(
                trial_dir / "resolved_inference_config.yaml"
            ),
        }
        if trial.attempt_count > 0:
            attempt = trial_dir / "attempts" / f"attempt_{trial.attempt_count:06d}"
            logs["attempt_stdout"] = str(attempt / "stdout.log")
            logs["attempt_stderr"] = str(attempt / "stderr.log")
        repo_context = load_prompt(
            "debug_repo_context",
            trial_id=trial.trial_id,
            status=trial.status,
            patch=trial.config_patch,
            resolved_training=read_optional(trial_dir / "resolved_training_config.yaml")
            or "(missing)",
            resolved_inference=read_optional(
                trial_dir / "resolved_inference_config.yaml"
            )
            or "(missing)",
            stage_status=OmegaConf.to_yaml(
                OmegaConf.create(_read_stage_status(trial_dir))
            ),
            base_configs=load_prompt(
                "debug_base_configs",
                training_config=base_config_text(context, "training"),
                inference_config=base_config_text(context, "inference"),
                metrics_config=base_config_text(context, "metrics"),
            ),
        )
        code_edit = getattr(context.config.atlas, "code_edit", None)
        allowed_actions = ["file_write"]
        if bool(getattr(code_edit, "allow_pixi", True)):
            allowed_actions.append("pixi_add")
        return AgentRequest(
            task="debug",
            objective=read_optional(context.study_dir / "program.md"),
            knowledge=read_optional(
                context.study_dir / "knowledge" / "knowledge_pack.md"
            ),
            repo_context=repo_context,
            trial_history_csv=read_optional(context.study_dir / "trials.csv"),
            latest_metrics=trial.metrics,
            context_files=logs,
            allowed_actions=allowed_actions,
            output_schema=load_schema("debug"),
        )

    def run(self, context) -> StageResult:
        """Diagnose the failure, apply the agent's patch, and decide on a retry."""
        trial = context.current_trial
        assert trial is not None
        max_attempts = int(getattr(context.config.atlas.trial, "max_attempts", 0) or 0)
        retry_available = max_attempts <= 0 or trial.attempt_count < max_attempts
        trial_dir = context.get_trial_dir()
        payload = {"trial_id": trial.trial_id}
        response = context.agent.run(
            self._build_request(context, trial), artifact_dir=trial_dir
        )
        if response.status != "success":
            return StageResult(
                status="continue",
                message=(
                    "Debug agent failed; retrying the same trial without a fix."
                    if retry_available
                    else "Debug agent failed and the trial attempt limit was reached."
                ),
                next_node="run_trial" if retry_available else "reflect",
                payload=payload,
            )

        structured = dict(response.structured or {})
        config_patches = structured["config_patches"]
        patch, removed = split_patch_by_search_space(
            convert_pairs_to_dict(config_patches["training"]),
            context.config.atlas.search_space,
        )
        removed += [k for k in patch if k in RUNTIME_KEYS]
        patch = strip_runtime_keys(patch)
        inference_patch, removed_inference = self._sanitize_inference_patch(
            convert_pairs_to_dict(config_patches["inference"])
        )
        stages_before = _read_stage_status(trial_dir).get("stages", {})
        inference_failed = any(
            stages_before.get(name, {}).get("status") in {"failed", "timeout"}
            for name in ("infer", "measure")
        )
        if inference_patch and not inference_failed:
            # Only an inference/measure failure justifies touching evaluation.
            removed_inference += sorted(inference_patch)
            inference_patch = {}
        files_modified = list(structured.get("files_modified", []) or [])
        should_retry = bool(
            structured.get(
                "should_retry", bool(patch or inference_patch or files_modified)
            )
        )
        debug_note = "\n".join(
            [
                "# Debug Result",
                "",
                f"- root_cause: {structured.get('root_cause', '')}",
                "- fix_strategy: "
                + str(structured.get("fix_strategy", response.content or "")),
                f"- files_modified: {files_modified}",
                f"- removed_training_keys: {removed}",
                f"- removed_inference_keys: {removed_inference}",
                f"- should_retry: {should_retry}",
                "",
            ]
        )
        (trial_dir / "debug.md").write_text(debug_note, encoding="utf-8")
        trial.reflection = (trial.reflection + "\n\n" + debug_note).strip()
        artifacts = {"debug": str(trial_dir / "debug.md")}

        if not retry_available or structured.get("should_retry") is False:
            context.state.update_trial(trial)
            return StageResult(
                status="continue",
                message=(
                    "Debug declined retry for unrecoverable failure."
                    if retry_available
                    else f"Debug finished; {trial.trial_id} reached its attempt limit."
                ),
                next_node="reflect",
                payload=payload,
                artifacts=artifacts,
            )
        if not patch and not inference_patch and not files_modified:
            context.state.update_trial(trial)
            return StageResult(
                status="success",
                message="Debug found no fix; retrying the same trial unchanged.",
                next_node="run_trial",
                payload=payload,
                artifacts=artifacts,
            )

        paths = runtime_patch(context, trial_dir, trial.trial_id)
        eval_paths = runtime_patch(context, trial_dir, trial.trial_id, inference=True)
        if patch:
            # Re-resolve the trial's configs with the combined (parent + debug) patch.
            trial.config_patch = {**strip_runtime_keys(trial.config_patch), **patch}
            write_resolved_config(
                context, trial_dir, "training", trial.config_patch, paths
            )
            save_yaml(
                trial_dir / "config_patch.yaml", trial.config_patch, resolve=False
            )
            write_resolved_config(context, trial_dir, "metrics", eval_paths)
        if patch or inference_patch:
            patch_file = trial_dir / "inference_config_patch.yaml"
            combined = {}
            if patch_file.exists():
                combined.update(
                    OmegaConf.to_container(OmegaConf.load(patch_file), resolve=True)
                    or {}
                )
            combined.update(inference_patch)
            write_resolved_config(context, trial_dir, "inference", combined, eval_paths)
            if combined:
                save_yaml(patch_file, combined, resolve=False)

        stale_ckpt = trial_dir / "exp" / "last.ckpt"
        if files_modified:
            stages = list(_read_stage_status(trial_dir).get("stages", {}))
            _invalidate_stages(trial_dir, stages, "source files modified")
            stale_ckpt.unlink(missing_ok=True)
        else:
            invalidated = set()
            if patch:
                invalidated |= {"train", "infer", "measure"}
                if any(k.startswith("dataset.preprocessor.") for k in patch):
                    invalidated.add("collect_stats")
                if any(k == "tokenizer" or k.startswith("tokenizer.") for k in patch):
                    invalidated |= {"train_tokenizer", "collect_stats"}
                stale_ckpt.unlink(missing_ok=True)
            if inference_patch:
                invalidated |= {"infer", "measure"}
            if invalidated:
                _invalidate_stages(
                    trial_dir, sorted(invalidated), "debug config patch applied"
                )
        context.state.update_trial(trial)
        return StageResult(
            status="success",
            message=f"Debug fix applied to {trial.trial_id}; retrying as next attempt.",
            next_node=(
                "run_trial"
                if (patch or inference_patch) and not files_modified
                else None
            ),
            payload=payload,
            artifacts=artifacts,
        )
