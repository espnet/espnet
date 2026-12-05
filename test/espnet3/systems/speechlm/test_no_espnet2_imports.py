"""Ensure native SpeechLM imports do not require the ESPnet2 package."""

import subprocess
import sys


def test_native_speechlm_imports_without_espnet2():
    """A fresh interpreter prevents cached legacy modules from masking imports."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['espnet2'] = None\n"
            "sys.modules['dask'] = None; sys.modules['dask_jobqueue'] = None; sys.modules['dask_cuda'] = None; sys.modules['psutil'] = None\n"
            "from espnet3.systems.speechlm.src.model import _all_job_types\n"
            "from espnet3.systems.speechlm.src.model.speechlm.multimodal_io "
            "import audio\n"
            "from espnet3.systems.speechlm import system\n"
            "assert 'speechlm' in _all_job_types\n"
            "assert audio.DiscreteAudioIO.__module__.startswith('espnet3.')\n"
            "assert system.SpeechLMSystem.__module__.startswith('espnet3.')\n",
        ],
        check=True,
    )
