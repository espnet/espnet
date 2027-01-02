"""Study config loading: recipe ``conf/atlas*.yaml`` over the packaged defaults."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from espnet3.bin.atlas.resources import load_atlas_defaults


def load_atlas_config(config_path: Path):
    """Load and validate a study config merged over ``atlas_defaults.yaml``."""
    config = OmegaConf.merge(load_atlas_defaults(), OmegaConf.load(config_path))
    OmegaConf.resolve(config)
    submission = config.atlas.get("submission")
    if submission is None:
        raise ValueError(
            "atlas.submission is required: give atlas.submission.instructions "
            "(how to submit jobs) and atlas.submission.resources; leave the "
            "instructions out to run jobs as local processes"
        )
    run_in = submission.get("controller", {}).get("run_in", "local")
    if run_in not in ("local", "queue"):
        raise ValueError(
            f"atlas.submission.controller.run_in must be 'local' or 'queue', "
            f"got {run_in!r}"
        )
    if run_in == "queue" and not submission.get("instructions"):
        raise ValueError(
            "atlas.submission.instructions is required when "
            "atlas.submission.controller.run_in is 'queue'"
        )
    mode = (config.atlas.get("metric") or {}).get("mode")
    if mode not in ("min", "max"):
        raise ValueError(f"atlas.metric.mode must be 'min' or 'max', got {mode!r}")
    return config
