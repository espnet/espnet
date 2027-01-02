"""Fixtures shared by the Atlas tests."""

import pytest

from test.espnet3.bin.atlas._helpers import RecipeEnv


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Build a tiny recipe, state store and ``StageContext`` factory."""
    return RecipeEnv(tmp_path, monkeypatch)
