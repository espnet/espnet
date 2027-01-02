"""Load the recipe's base configs and resolve a trial's patched copies of them."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core.utils import apply_dotted_patch, save_yaml
from espnet3.utils.config_utils import load_and_merge_config

#: Keys Atlas sets per trial; an agent patch may never carry them.
RUNTIME_KEYS = frozenset({"exp_dir", "stats_dir", "recipe_dir", "data_dir", "exp_tag"})
#: Config role -> (``atlas.recipe`` key, TEMPLATE config name, resolved file name).
ROLES = {
    "training": ("training_config", "training.yaml", "resolved_training_config.yaml"),
    "inference": (
        "inference_config",
        "inference.yaml",
        "resolved_inference_config.yaml",
    ),
    "metrics": ("metrics_config", "metrics.yaml", "resolved_metrics_config.yaml"),
}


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
    key, name, _ = ROLES[role]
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


def resolve_config(context, role: str, *patches: dict) -> dict:
    """Apply ``patches`` in order to the base config of ``role`` and resolve it."""
    cfg = load_base_config(context, role)
    for patch in patches:
        apply_dotted_patch(cfg, patch)
    return OmegaConf.to_container(cfg, resolve=True)


def write_resolved_config(context, trial_dir: Path, role: str, *patches: dict) -> Path:
    """Resolve the config of ``role`` with ``patches`` into the trial directory."""
    out = trial_dir / ROLES[role][2]
    save_yaml(out, resolve_config(context, role, *patches))
    return out
