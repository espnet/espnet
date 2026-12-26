"""Tests for the configs of the LibriSpeech 960h transducer recipe."""

from pathlib import Path

import pytest
from hydra.utils import get_class

import espnet3.systems.base.system  # noqa: F401  (registers the resolvers)
from espnet3.utils.config_utils import load_and_merge_config

CONF = Path(__file__).parents[4] / "egs3/librispeech/transducer/conf"


def _load(name):
    return load_and_merge_config(
        CONF / name,
        config_name="training.yaml",
        default_package="egs3.TEMPLATE.transducer",
        resolve=False,
    )


@pytest.mark.parametrize("name", sorted(p.name for p in CONF.glob("training_*.yaml")))
def test_training_config_names_existing_classes(name):
    """The three train splits are listed and every loss class can be imported."""
    config = _load(name)
    assert len(config.dataset.train) == 3
    assert len(config.model.losses) == 2
    for loss in config.model.losses.values():
        get_class(loss["_target_"])


@pytest.mark.parametrize("name", sorted(p.name for p in CONF.glob("inference*.yaml")))
def test_inference_config_names_an_existing_search(name):
    """The search of every inference config can be imported."""
    config = load_and_merge_config(
        CONF / name,
        config_name="inference.yaml",
        default_package="egs3.TEMPLATE.transducer",
        resolve=False,
    )
    get_class(config.model.search["_target_"])
    assert len(config.dataset.test) == 4


def test_missing_config_is_an_error():
    """A config that does not exist is reported."""
    with pytest.raises(FileNotFoundError):
        _load("training_missing.yaml")
