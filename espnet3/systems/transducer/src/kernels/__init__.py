"""Triton GPU kernels of the transducer losses.

Importing a kernel module needs ``triton``. The kernels run on CUDA, or on CPU
through Triton's interpreter (``TRITON_INTERPRET=1``), which is only for tests.
"""

import contextlib
import importlib.util
import os

import torch


def kernels_available(device: torch.device) -> bool:
    """Tell whether the kernels can run on tensors of ``device``."""
    if importlib.util.find_spec("triton") is None:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return device.type == "cpu"
    return device.type == "cuda"


def on_device(device: torch.device):
    """Make ``device`` current while a kernel is launched.

    Triton launches on the current GPU, which need not be the one that holds the
    tensors.
    """
    if device.type == "cuda":
        return torch.cuda.device(device)
    return contextlib.nullcontext()
