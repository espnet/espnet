"""Ensure native SpeechLM imports do not require the ESPnet2 package."""

import subprocess
import sys

import pytest


def test_native_speechlm_imports_without_espnet2():
    """A new interpreter prevents pytest collection from caching imports."""
    pytest.importorskip("transformers")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['espnet2'] = None\n"
            "from espnet3.systems.speechlm.src.model import _all_job_types\n"
            "from espnet3.systems.speechlm.src.model.speechlm.multimodal_io "
            "import audio\n"
            "assert 'speechlm' in _all_job_types\n"
            "assert audio.DiscreteAudioIO.__module__.startswith('espnet3.')\n",
        ],
        check=True,
    )
