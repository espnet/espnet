"""Ensure native SpeechLM imports do not require the ESPnet2 package."""

import importlib
import sys


def test_native_speechlm_imports_without_espnet2(monkeypatch):
    """Import model and audio code with the legacy package unavailable."""
    monkeypatch.setitem(sys.modules, "espnet2", None)
    for module_name in (
        "espnet3.systems.speechlm.src.model",
        "espnet3.systems.speechlm.src.model.speechlm.multimodal_io.audio",
    ):
        importlib.import_module(module_name)
