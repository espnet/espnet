"""Fixtures for the GAN SVS system tests."""

import pytest

from espnet3.components.data import data_organizer as data_organizer_module
from test.espnet3.systems.esp2_gan_svs._gan_dummies import DummyDataset


@pytest.fixture(autouse=True)
def patch_dataset_reference(monkeypatch):
    """Serve the dummy dataset for every dataset reference the organizer resolves."""
    monkeypatch.setattr(
        data_organizer_module,
        "instantiate_dataset_reference",
        lambda config, recipe_dir=None: DummyDataset(),
    )
