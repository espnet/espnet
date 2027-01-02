"""Deterministic config handling behind the propose and debug skills."""

from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.models import StageResult, Trial
from espnet3.bin.atlas.core.utils import (
    apply_dotted_patch,
    convert_pairs_to_dict,
    save_yaml,
    split_patch_by_search_space,
)
from espnet3.bin.atlas.stages.trial_files import TrialDir
from espnet3.utils.config_utils import load_and_merge_config

#: Keys Atlas sets per trial; an agent patch may never carry them.
RUNTIME_KEYS = frozenset({"exp_dir", "stats_dir", "recipe_dir", "data_dir", "exp_tag"})
_INFERENCE_RUNTIME_KEYS = RUNTIME_KEYS | {"inference_dir"}
#: Config role -> (``atlas.recipe`` key, TEMPLATE config name).
ROLES = {
    "training": ("training_config", "training.yaml"),
    "inference": ("inference_config", "inference.yaml"),
    "metrics": ("metrics_config", "metrics.yaml"),
}
#: ``run.py`` stages a proposal may ask for before ``train``.
KNOWN_EXTRA_STAGES = frozenset({"create_dataset", "train_tokenizer", "collect_stats"})
_INFLIGHT_STATUSES = frozenset({"running", "proposing", "proposed"})
_PATH_KEYS = frozenset({"exp_dir", "exp_tag", "recipe_dir", "data_dir"})


# ------------------------------------------------------------- base configs
def strip_runtime_keys(patch: dict) -> dict:
    """Return ``patch`` without the trial runtime keys."""
    return {key: value for key, value in patch.items() if key not in RUNTIME_KEYS}


def runtime_patch(context, trial_dir: Path, trial_id: str, inference=False) -> dict:
    """Return the runtime path keys Atlas sets for every trial."""
    patch = {
        "recipe_dir": str(context.recipe_dir),
        "data_dir": str(context.recipe_dir / "data"),
        "exp_tag": trial_id,
        "exp_dir": str(trial_dir / "exp"),
    }
    if inference:
        patch["inference_dir"] = str(trial_dir / "inference")
    return patch


def load_base_config(context, role: str):
    """Load the recipe's unresolved base config of ``role``."""
    key, name = ROLES[role]
    return load_and_merge_config(
        context.recipe_dir / getattr(context.config.atlas.recipe, key),
        config_name=name,
        resolve=False,
    )


def base_config_text(context, role: str) -> str:
    """Return the base config of ``role`` as YAML, or ``(unavailable)``."""
    try:
        return OmegaConf.to_yaml(load_base_config(context, role))
    except Exception:
        return "(unavailable)"


def base_configs_markdown(context, notes: dict[str, str]) -> str:
    """Render the three base configs as Markdown sections with ``notes`` headings."""
    sections = []
    for role in ROLES:
        sections.append(
            f"### {notes[role]}\n```yaml\n{base_config_text(context, role)}```"
        )
    return "\n\n".join(sections)


def resolve_config(context, role: str, *patches: dict) -> dict:
    """Apply ``patches`` in order to the base config of ``role`` and resolve it."""
    config = load_base_config(context, role)
    for patch in patches:
        apply_dotted_patch(config, patch)
    return OmegaConf.to_container(config, resolve=True)


def write_resolved_config(
    context, trial_dir: TrialDir, role: str, *patches: dict
) -> Path:
    """Resolve the config of ``role`` with ``patches`` into the trial directory."""
    save_yaml(trial_dir.resolved(role), resolve_config(context, role, *patches))
    return trial_dir.resolved(role)


def inflight_patches(trials: list[Trial], except_id: str) -> list[dict]:
    """Return the hyperparameter patches of trials still in flight."""
    return [
        strip_runtime_keys(trial.config_patch)
        for trial in trials
        if trial.status in _INFLIGHT_STATUSES and trial.trial_id != except_id
    ]


# ------------------------------------------------------------------- dedupe
def _normalize(value, trial_dir: Path):
    """Remove trial-specific paths before comparing effective configs."""
    if isinstance(value, dict):
        return {
            key: _normalize(item, trial_dir)
            for key, item in value.items()
            if key not in _PATH_KEYS
        }
    if isinstance(value, list):
        return [_normalize(item, trial_dir) for item in value]
    if isinstance(value, str):
        return value.replace(str(trial_dir), "<trial_dir>")
    return value


def config_signature(config, trial_dir: Path) -> str:
    """Create a stable signature for a resolved training config."""
    plain = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    plain = _normalize(plain, trial_dir)
    if isinstance(plain.get("trainer"), dict):
        plain["trainer"].pop(
            "logger", None
        )  # logger names identify runs, not experiments
    return json.dumps(plain, sort_keys=True, ensure_ascii=False, default=str)


def find_duplicate(context, trials, trial_id, hp_patch, train_plain):
    """Return ``(trial, kind)`` that ``trial_id`` duplicates, or ``(None, None)``."""
    candidate = config_signature(train_plain, context.study_dir / "trials" / trial_id)
    for other in trials:
        if other.trial_id == trial_id:
            continue
        if other.status == "cancelled" and other.resolved_config_path is None:
            continue
        if strip_runtime_keys(other.config_patch) == hp_patch:
            return other, "patch"
        path = other.resolved_config_path
        if path is not None and path.is_file():
            other_dir = context.study_dir / "trials" / other.trial_id
            if candidate == config_signature(OmegaConf.load(path), other_dir):
                return other, "effective training config"
    return None, None


# ------------------------------------------------------------------ propose
def cancel(context, trial: Trial, status: str, message: str) -> StageResult:
    """Cancel the provisional trial and return a failure/duplicate result."""
    trial.status = "cancelled"
    context.state.update_trial(trial)
    return StageResult(
        status=status, message=message, payload={"trial_id": trial.trial_id}
    )


def propose_configs(context, trial: Trial, reply: dict) -> StageResult:
    """Validate the proposed patch, dedupe it and write the trial's configs."""
    trial_dir = TrialDir(context.study_dir, trial.trial_id)
    patch, removed = split_patch_by_search_space(
        convert_pairs_to_dict(reply["config_patches"]["training"]),
        context.config.atlas.search_space,
    )
    if not patch and removed:
        message = f"Patch became empty after validation. removed={removed}"
        return cancel(context, trial, "failure", message)
    hp_patch = strip_runtime_keys(patch)
    effective = {**patch, **runtime_patch(context, trial_dir.path, trial.trial_id)}
    # Patch before resolving so interpolations follow the patched values.
    train_plain = resolve_config(context, "training", effective)
    trials = context.state.list_trials(context.scheduler.study_id)
    duplicate, kind = find_duplicate(
        context, trials, trial.trial_id, hp_patch, train_plain
    )
    if duplicate is not None:
        message = f"Duplicate {kind}: same as {duplicate.trial_id}"
        result = cancel(context, trial, "duplicate", message)
        if kind != "patch":
            result.payload["duplicate_of"] = duplicate.trial_id
        return result

    save_yaml(trial_dir.resolved("training"), train_plain)
    # Evaluation is a study invariant: only runtime paths change in these.
    eval_paths = runtime_patch(context, trial_dir.path, trial.trial_id, inference=True)
    write_resolved_config(context, trial_dir, "inference", eval_paths)
    write_resolved_config(context, trial_dir, "metrics", eval_paths)
    trial_dir.write_patch(hp_patch)
    (trial_dir / "rationale.md").write_text(trial.rationale, encoding="utf-8")
    trial.extra_stages = [
        stage for stage in trial.extra_stages if stage in KNOWN_EXTRA_STAGES
    ]
    trial.config_patch = effective
    trial.resolved_config_path = trial_dir.resolved("training")
    trial_dir.write_meta(trial, hp_patch, removed_keys=removed)
    trial.status = "proposed"
    context.state.update_trial(trial)
    artifacts = {"trial_dir": str(trial_dir.path)}
    for role in ROLES:
        artifacts[f"{role}_config"] = str(trial_dir.resolved(role))
    return StageResult(
        status="success",
        message=f"Proposed {trial.trial_id}",
        payload={"trial_id": trial.trial_id},
        artifacts=artifacts,
    )


# -------------------------------------------------------------------- debug
def failed_stage(context, trial: Trial) -> str | None:
    """Return which ``run_trial`` command failed last (``train``/``eval``), if any."""
    last = context.state.last_node_result(
        context.scheduler.study_id, "run_trial", trial.trial_id
    )
    return last.payload.get("failed_stage") if last else None


def _sanitize_inference_patch(patch: dict) -> tuple[dict, list[str]]:
    """Drop inference keys that could redirect trial-owned outputs."""
    removed = []
    kept = {}
    for key, value in patch.items():
        key = str(key)
        if not key or key.split(".", 1)[0] in _INFERENCE_RUNTIME_KEYS:
            removed.append(key)
        else:
            kept[key] = value
    return kept, removed


def apply_debug_fix(context, trial: Trial, reply: dict) -> dict:
    """Apply the debug reply's config patches; return what changed and was dropped."""
    trial_dir = TrialDir(context.study_dir, trial.trial_id)
    patch, removed = split_patch_by_search_space(
        convert_pairs_to_dict(reply["config_patches"]["training"]),
        context.config.atlas.search_space,
    )
    removed += [key for key in patch if key in RUNTIME_KEYS]
    patch = strip_runtime_keys(patch)
    inference, removed_inference = _sanitize_inference_patch(
        convert_pairs_to_dict(reply["config_patches"]["inference"])
    )
    if inference and failed_stage(context, trial) != "eval":
        # Only an inference/measure failure justifies touching evaluation.
        removed_inference += sorted(inference)
        inference = {}
    files_modified = list(reply.get("files_modified") or [])

    paths = runtime_patch(context, trial_dir.path, trial.trial_id)
    eval_paths = runtime_patch(context, trial_dir.path, trial.trial_id, inference=True)
    if patch:
        # Re-resolve the trial's configs with the combined (parent + debug) patch.
        trial.config_patch = {**strip_runtime_keys(trial.config_patch), **patch}
        write_resolved_config(context, trial_dir, "training", trial.config_patch, paths)
        trial_dir.write_patch(trial.config_patch)
        write_resolved_config(context, trial_dir, "metrics", eval_paths)
    if patch or inference:
        patch_file = trial_dir / "inference_config_patch.yaml"
        combined = {}
        if patch_file.exists():
            combined.update(
                OmegaConf.to_container(OmegaConf.load(patch_file), resolve=True) or {}
            )
        combined.update(inference)
        write_resolved_config(context, trial_dir, "inference", combined, eval_paths)
        if combined:
            trial_dir.write_patch(combined, "inference")
    if patch or files_modified:  # training must restart, not resume
        trial_dir.last_ckpt.unlink(missing_ok=True)
    return {
        "patch": patch,
        "inference": inference,
        "files_modified": files_modified,
        "removed_training_keys": removed,
        "removed_inference_keys": removed_inference,
    }
