"""Ensure native SpeechLM imports do not require the ESPnet2 package."""

import subprocess
import sys

import pytest


def test_native_speechlm_imports_without_espnet2():
    """A fresh interpreter prevents cached legacy modules from masking imports."""
    pytest.importorskip("transformers")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "for mod in ('espnet2', 'dask', 'dask_jobqueue', 'dask_cuda', 'psutil'):\n"
            "    sys.modules[mod] = None\n"
            "from espnet3.systems.speechlm.src.model import _all_job_types\n"
            "from espnet3.systems.speechlm.src.model.speechlm.multimodal_io "
            "import audio\n"
            "from espnet3.systems.speechlm import inference\n"
            "assert 'speechlm' in _all_job_types\n"
            "assert audio.DiscreteAudioIO.__module__.startswith('espnet3.')\n"
            "assert inference.BagpiperInference.__module__.startswith('espnet3.')\n",
        ],
        check=True,
    )
