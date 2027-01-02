"""Study config loading: a recipe's ``conf/atlas*.yaml`` over the packaged defaults."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.study_files import StudyDir
from espnet3.bin.atlas.resources import load_atlas_defaults
from espnet3.utils.config_utils import load_config_with_defaults


def load_study_config(study_dir: Path) -> DictConfig:
    """Load a study's frozen ``atlas.yaml``, failing if the study is not initialized."""
    path = StudyDir(study_dir).config
    if not path.is_file():
        raise AtlasError(f"{study_dir} is not an Atlas study: {path} is missing")
    config = OmegaConf.load(path)
    OmegaConf.resolve(config)
    return config


def load_atlas_config(config_path: Path) -> DictConfig:
    """Load a recipe's study config over ``atlas_defaults.yaml`` and validate it."""
    recipe_config = load_config_with_defaults(str(config_path), resolve=False)
    config = OmegaConf.merge(load_atlas_defaults(), recipe_config)
    OmegaConf.resolve(config)
    validate_atlas_config(config)
    return config


def validate_atlas_config(config: DictConfig) -> None:
    """Check the settings Atlas cannot default; raise on the first gap found."""
    atlas = config.atlas
    for key in ("study_name", "study_dir", "application"):
        if not atlas.get(key):
            raise AtlasError(f"atlas.{key} is required")
    if not atlas.get("metric") or not atlas.metric.get("name"):
        raise AtlasError("atlas.metric.name is required (the score to optimize)")
    if atlas.metric.mode not in ("min", "max"):
        raise AtlasError(
            f"atlas.metric.mode must be 'min' or 'max', got {atlas.metric.mode!r}"
        )
    if "resources" not in atlas.submission:
        raise AtlasError(
            "atlas.submission.resources is required (the resources of one trial "
            "job); give atlas.submission.instructions too unless jobs run as local "
            "processes"
        )
    run_in = atlas.submission.controller.run_in
    if run_in not in ("local", "queue"):
        raise AtlasError(
            f"atlas.submission.controller.run_in must be 'local' or 'queue', "
            f"got {run_in!r}"
        )
    if run_in == "queue" and not atlas.submission.instructions:
        raise AtlasError(
            "atlas.submission.instructions is required when "
            "atlas.submission.controller.run_in is 'queue'"
        )
    for key, value in atlas.budget.items():
        if int(value) < 0:
            raise AtlasError(f"atlas.budget.{key} must not be negative, got {value}")
    if int(atlas.early_stopping.check_every_epochs) < 0:
        raise AtlasError("atlas.early_stopping.check_every_epochs must not be negative")
