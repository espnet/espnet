"""Study config loading: recipe ``conf/atlas*.yaml`` over the packaged defaults."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.study_files import StudyDir
from espnet3.bin.atlas.resources import load_atlas_defaults


def load_study_config(study_dir: Path):
    """Load a study's frozen ``atlas.yaml``, failing if the study is not initialized."""
    path = StudyDir(study_dir).config
    if not path.is_file():
        raise AtlasError(f"{study_dir} is not an Atlas study: {path} is missing")
    config = OmegaConf.load(path)
    OmegaConf.resolve(config)
    return config


def load_atlas_config(config_path: Path):
    """Load and validate a study config merged over ``atlas_defaults.yaml``."""
    config = OmegaConf.merge(load_atlas_defaults(), OmegaConf.load(config_path))
    OmegaConf.resolve(config)
    submission = config.atlas.submission
    if "resources" not in submission:
        raise ValueError(
            "atlas.submission.resources is required (the resources of one trial "
            "job); give atlas.submission.instructions too unless jobs run as local "
            "processes"
        )
    run_in = submission.controller.run_in
    if run_in not in ("local", "queue"):
        raise ValueError(
            f"atlas.submission.controller.run_in must be 'local' or 'queue', "
            f"got {run_in!r}"
        )
    if run_in == "queue" and not submission.instructions:
        raise ValueError(
            "atlas.submission.instructions is required when "
            "atlas.submission.controller.run_in is 'queue'"
        )
    mode = (config.atlas.get("metric") or {}).get("mode")
    if mode not in ("min", "max"):
        raise ValueError(f"atlas.metric.mode must be 'min' or 'max', got {mode!r}")
    return config
