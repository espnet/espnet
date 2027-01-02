"""Tests for study config loading and validation."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core import AtlasError
from espnet3.bin.atlas.core.config import load_atlas_config, validate_atlas_config
from espnet3.bin.atlas.resources import load_atlas_defaults

MINIMAL = """\
atlas:
  study_name: s1
  study_dir: exp/atlas/s1
  metric: {name: wer, mode: min}
  submission: {resources: {gpus: 1}}
"""


def test_load_atlas_config_fills_the_packaged_defaults(tmp_path):
    path = tmp_path / "atlas.yaml"
    path.write_text(MINIMAL, encoding="utf-8")
    config = load_atlas_config(path)
    assert config.atlas.application == "hyperparameter_search"
    assert config.atlas.budget.max_parallel_trials == 1
    assert config.atlas.submission.controller.run_in == "local"
    assert config.atlas.submission.resources.gpus == 1


def test_load_atlas_config_composes_hydra_style_defaults(tmp_path):
    """A recipe config may pull shared settings in through ``defaults``."""
    (tmp_path / "budget.yaml").write_text(
        "atlas:\n  budget: {max_trials: 7}\n", encoding="utf-8"
    )
    path = tmp_path / "atlas.yaml"
    path.write_text("defaults:\n  - budget\n  - _self_\n" + MINIMAL, encoding="utf-8")
    assert load_atlas_config(path).atlas.budget.max_trials == 7


def _config(**overrides):
    """Return the minimal config merged over the defaults, with ``overrides``."""
    return OmegaConf.merge(
        load_atlas_defaults(), OmegaConf.create(MINIMAL), {"atlas": overrides}
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"study_name": ""}, "atlas.study_name is required"),
        ({"metric": {"name": ""}}, "atlas.metric.name is required"),
        ({"metric": {"mode": "maximize"}}, "metric.mode must be 'min' or 'max'"),
        ({"submission": {"controller": {"run_in": "slurm"}}}, "run_in must be"),
        (
            {"submission": {"controller": {"run_in": "queue"}}},
            "instructions is required",
        ),
        ({"budget": {"max_trials": -1}}, "max_trials must not be negative"),
        ({"early_stopping": {"check_every_epochs": -2}}, "must not be negative"),
    ],
)
def test_validate_atlas_config_reports_the_first_gap(overrides, message):
    with pytest.raises(AtlasError, match=message):
        validate_atlas_config(_config(**overrides))


def test_validate_atlas_config_requires_submission_resources():
    config = _config()
    del config.atlas.submission["resources"]
    with pytest.raises(AtlasError, match="submission.resources is required"):
        validate_atlas_config(config)
