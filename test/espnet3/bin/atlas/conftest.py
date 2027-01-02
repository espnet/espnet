"""Fixtures shared by the Atlas tests."""

import pytest

from espnet3.bin.atlas.core.state import StateStore
from test.espnet3.bin.atlas._helpers import STUDY, RecipeEnv


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Build a tiny recipe, state store and ``StageContext`` factory."""
    return RecipeEnv(tmp_path, monkeypatch)


@pytest.fixture
def store(tmp_path):
    """Return a state store with the study created."""
    store = StateStore(tmp_path)
    store.create_or_load_study(STUDY, tmp_path)
    return store
