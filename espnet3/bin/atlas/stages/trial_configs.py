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


# ------------------------------------------------------------- base configs
def strip_runtime_keys(patch: dict) -> dict:
    """Return ``patch`` without the trial runtime keys."""
    return {k: v for k, v in patch.items() if k not in RUNTIME_KEYS}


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
    return "\n\n".join(
        f"### {notes[role]}\n```yaml\n{base_config_text(context, role)}```"
        for role in ROLES
    )


def resolve_config(context, role: str, *patches: dict) -> dict:
    """Apply ``patches`` in order to the base config of ``role`` and resolve it."""
    cfg = load_base_config(context, role)
    for patch in patches:
        apply_dotted_patch(cfg, patch)
    return OmegaConf.to_container(cfg, resolve=True)


def write_resolved_config(context, td: TrialDir, role: str, *patches: dict) -> Path:
    """Resolve the config of ``role`` with ``patches`` into the trial directory."""
    save_yaml(td.resolved(role), resolve_config(context, role, *patches))
    return td.resolved(role)


def inflight_patches(trials: list[Trial], except_id: str) -> list[dict]:
    """Return the hyperparameter patches of trials still in flight."""
    return [
        strip_runtime_keys(t.config_patch)
        for t in trials
        if t.status in _INFLIGHT_STATUSES and t.trial_id != except_id
    ]


# ------------------------------------------------------------------- dedupe
def _normalize(value, trial_dir: Path):
    """Remove trial-specific paths before comparing effective configs."""
    if isinstance(value, dict):
        return {
            k: _normalize(v, trial_dir)
            for k, v in value.items()
            if k not in {"exp_dir", "exp_tag", "recipe_dir", "data_dir"}
        }
    if isinstance(value, list):
        return [_normalize(v, trial_dir) for v in value]
    if isinstance(value, str):
        return value.replace(str(trial_dir), "<trial_dir>")
    return value


def config_signature(config, trial_dir: Path) -> str:
    """Create a stable signature for a resolved training config."""
    plain = _normalize(
        OmegaConf.to_container(OmegaConf.create(config), resolve=True), trial_dir
    )
    if isinstance(
        plain.get("trainer"), dict
    ):  # logger names identify runs, not experiments
        plain["trainer"].pop("logger", None)
    return json.dumps(plain, sort_keys=True, ensure_ascii=False, default=str)


def find_duplicate(context, trials, trial_id, hp_patch, train_plain):
    """Return ``(trial, kind)`` that ``trial_id`` duplicates, or ``(None, None)``."""
    candidate = config_signature(train_plain, context.study_dir / "trials" / trial_id)
    for other in trials:
        if other.trial_id == trial_id or (
            other.status == "cancelled" and other.resolved_config_path is None
        ):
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
    td = TrialDir(context.study_dir, trial.trial_id)
    patch, removed = split_patch_by_search_space(
        convert_pairs_to_dict(reply["config_patches"]["training"]),
        context.config.atlas.search_space,
    )
    if not patch and removed:
        return cancel(
            context,
            trial,
            "failure",
            f"Patch became empty after validation. removed={removed}",
        )
    hp_patch = strip_runtime_keys(patch)
    effective = {**patch, **runtime_patch(context, td.path, trial.trial_id)}
    # Patch before resolving so interpolations follow the patched values.
    train_plain = resolve_config(context, "training", effective)
    trials = context.state.list_trials(context.scheduler.study_id)
    duplicate, kind = find_duplicate(
        context, trials, trial.trial_id, hp_patch, train_plain
    )
    if duplicate is not None:
        result = cancel(
            context,
            trial,
            "duplicate",
            f"Duplicate {kind}: same as {duplicate.trial_id}",
        )
        if kind != "patch":
            result.payload["duplicate_of"] = duplicate.trial_id
        return result

    save_yaml(td.resolved("training"), train_plain)
    # Evaluation is a study invariant: only runtime paths change in these.
    eval_paths = runtime_patch(context, td.path, trial.trial_id, inference=True)
    write_resolved_config(context, td, "inference", eval_paths)
    write_resolved_config(context, td, "metrics", eval_paths)
    td.write_patch(hp_patch)
    (td / "rationale.md").write_text(trial.rationale, encoding="utf-8")
    trial.extra_stages = [s for s in trial.extra_stages if s in KNOWN_EXTRA_STAGES]
    trial.config_patch = effective
    trial.resolved_config_path = td.resolved("training")
    td.write_meta(trial, hp_patch, removed_keys=removed)
    trial.status = "proposed"
    context.state.update_trial(trial)
    return StageResult(
        status="success",
        message=f"Proposed {trial.trial_id}",
        payload={"trial_id": trial.trial_id},
        artifacts={
            "trial_dir": str(td.path),
            **{f"{role}_config": str(td.resolved(role)) for role in ROLES},
        },
    )


# -------------------------------------------------------------------- debug
def failed_stage(context, trial: Trial) -> str | None:
    """Return which ``run_trial`` command failed last (``train``/``eval``), if any."""
    last = context.state.last_node_result(
        context.scheduler.study_id, "run_trial", trial.trial_id
    )
    return last.payload.get("failed_stage") if last else None


def apply_debug_fix(context, trial: Trial, reply: dict) -> dict:
    """Apply the debug reply's config patches; return what changed and was dropped."""
    td = TrialDir(context.study_dir, trial.trial_id)
    patch, removed = split_patch_by_search_space(
        convert_pairs_to_dict(reply["config_patches"]["training"]),
        context.config.atlas.search_space,
    )
    removed += [k for k in patch if k in RUNTIME_KEYS]
    patch = strip_runtime_keys(patch)
    inference = convert_pairs_to_dict(reply["config_patches"]["inference"])
    removed_inference = [
        str(k)
        for k in inference
        if not k or str(k).split(".", 1)[0] in _INFERENCE_RUNTIME_KEYS
    ]
    inference = {
        str(k): v for k, v in inference.items() if str(k) not in removed_inference
    }
    if inference and failed_stage(context, trial) != "eval":
        # Only an inference/measure failure justifies touching evaluation.
        removed_inference += sorted(inference)
        inference = {}
    files_modified = list(reply.get("files_modified") or [])

    paths = runtime_patch(context, td.path, trial.trial_id)
    eval_paths = runtime_patch(context, td.path, trial.trial_id, inference=True)
    if patch:
        # Re-resolve the trial's configs with the combined (parent + debug) patch.
        trial.config_patch = {**strip_runtime_keys(trial.config_patch), **patch}
        write_resolved_config(context, td, "training", trial.config_patch, paths)
        td.write_patch(trial.config_patch)
        write_resolved_config(context, td, "metrics", eval_paths)
    if patch or inference:
        patch_file = td / "inference_config_patch.yaml"
        combined = {}
        if patch_file.exists():
            combined.update(
                OmegaConf.to_container(OmegaConf.load(patch_file), resolve=True) or {}
            )
        combined.update(inference)
        write_resolved_config(context, td, "inference", combined, eval_paths)
        if combined:
            td.write_patch(combined, "inference")
    if patch or files_modified:  # training must restart, not resume
        td.last_ckpt.unlink(missing_ok=True)
    return {
        "patch": patch,
        "inference": inference,
        "files_modified": files_modified,
        "removed_training_keys": removed,
        "removed_inference_keys": removed_inference,
    }
